"""Persistent deployment journal with optimistic concurrency and private node leases."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import grpc

from .catalog import init_catalog, validate_pins
from .common import canonical, check, now_ms, sha
from .compiler import compile_graph
from .journal import Journal, Scope, database, initialize
from .node import Node
from .schema import Graph

log = logging.getLogger(__name__)
ACTIVE = {"RUNNING", "STARTING"}
SCOPE = "tenant=? AND test=? AND graph=?"


class Conflict(Exception):
    pass


class Controller:
    """One owner per AIS_HOME. The API process enforces the owner lock at startup."""

    def __init__(self, home: Path, node=None):
        self.home = home.resolve()
        initialize(self.home)
        self.db = self.home / "control.db"
        init_catalog(self.home)
        self.node = node or Node(self.home)
        self.journal = Journal(self.home)
        self.lock = threading.RLock()
        self.rollout_lock = threading.RLock()
        self.exit = threading.Event()
        self.thread = None
        self.correlator = None
        self.watchdog = None
        self.errors = {}
        self.retries = {}

    def _desired(self, scope):
        with database(self.db) as db:
            return db.execute(f"SELECT * FROM desired WHERE {SCOPE}", scope.key).fetchone()

    def version(self, scope, revision=None):
        if revision is None:
            row = self._desired(scope)
            if not row:
                raise FileNotFoundError("no desired graph")
            revision = row["revision"]
        with database(self.db) as db:
            row = db.execute(
                f"SELECT * FROM deployments WHERE {SCOPE} AND revision=?", (*scope.key, revision)
            ).fetchone()
            if not row:
                raise FileNotFoundError("version not found")
            return row

    def history(self, scope):
        with database(self.db) as db:
            return [
                dict(r)
                for r in db.execute(
                    f"SELECT revision,digest,created_ms,status,reason FROM deployments WHERE {SCOPE} ORDER BY revision DESC LIMIT 100",
                    scope.key,
                )
            ]

    def graphs(self, tenant, test):
        with database(self.db) as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT graph,revision,target,updated_ms FROM desired WHERE tenant=? AND test=? ORDER BY graph",
                    (tenant, test),
                )
            ]

    def status(self, scope):
        target = self._desired(scope)
        if not target:
            raise FileNotFoundError("graph not found")
        return {
            "target": target["target"],
            "revision": target["revision"],
            "node": self.node.inspect(scope),
            "last_error": self.errors.get(scope),
            "retry_in_s": max(0, round(self.retries.get(scope, (0, 0))[1] - time.monotonic(), 1)),
        }

    @staticmethod
    def _point_identity(db, scope, point):
        identity = (*scope.key, point.id, point.version)
        d = sha(canonical(point.model_dump()))
        existing = db.execute(
            f"SELECT digest FROM point_versions WHERE {SCOPE} AND point=? AND version=?",
            identity,
        ).fetchone()
        if existing and existing[0] != d:
            raise Conflict("calibration version is immutable")
        return identity, d

    def _candidate(self, tenant: str, graph: Graph, expected: int):
        scope = Scope(tenant, graph.test, graph.graph)
        old = self._desired(scope)
        if (old["revision"] if old else 0) != expected:
            raise Conflict("stale desired revision")
        with database(self.db) as db:
            last = (
                db.execute(f"SELECT max(revision) FROM deployments WHERE {SCOPE}", scope.key).fetchone()[
                    0
                ]
                or 0
            )
            pending = db.execute(
                f"SELECT 1 FROM deployments WHERE {SCOPE} AND status='PREPARED'", scope.key
            ).fetchone()
            if pending:
                raise Conflict("deployment outcome pending reconciliation")
        revision = last + 1
        data, digest = compile_graph(graph, self.home, tenant, revision)
        actual = self.node.inspect(scope)
        remote = actual["revision"] if actual else 0
        if remote and remote != expected:
            raise Conflict("node revision diverged")
        return scope, revision, remote, data, digest

    def validate(self, graph: Graph, tenant: str, expected: int, *, in_place: bool = False):
        with self.lock:
            scope, revision, remote, data, digest = self._candidate(tenant, graph, expected)
            with database(self.db) as db:
                validate_pins(db, tenant, graph.test, json.loads(data))
                for point in graph.points:
                    self._point_identity(db, scope, point)
            impact = self.node.preview(scope, revision, remote, data, digest, in_place)
        plan = json.loads(data)
        return {
            "digest": digest,
            "revision": revision,
            "impact": impact,
            "sources": [(s["id"], s["period_ms"]) for s in plan["sources"]],
            "models": [
                {k: m[k] for k in ("id", "uid", "mode", "sources", "period_ms", "artifact")}
                for m in plan["models"]
            ],
            "order": [n["id"] for n in plan["nodes"]],
            "points": list(plan["points"]),
        }

    def _finish(self, scope, rev, status, reason=None):
        with database(self.db, write=True) as db:
            db.execute(
                f"UPDATE deployments SET status=?,reason=? WHERE {SCOPE} AND revision=?",
                (status, reason, *scope.key, rev),
            )
            if status == "ACCEPTED":
                db.execute(
                    """INSERT INTO desired VALUES(?,?,?,?,'RUNNING',?) ON CONFLICT(tenant,test,graph)
                    DO UPDATE SET revision=excluded.revision,target='RUNNING',updated_ms=excluded.updated_ms""",
                    (*scope.key, rev, now_ms()),
                )
                self.errors.pop(scope, None)

    def apply(
        self,
        tenant: str,
        graph: Graph,
        expected: int,
        *,
        automatic: bool = False,
        pinned_digest: str | None = None,
        in_place: bool = False,
    ):
        with self.lock:
            scope, revision, remote, data, digest = self._candidate(tenant, graph, expected)
            if pinned_digest is not None and digest != pinned_digest:
                raise Conflict("previewed plan changed before deployment")
            with database(self.db, write=True) as db:
                validate_pins(db, tenant, graph.test, json.loads(data))
                for point in graph.points:
                    identity, d = self._point_identity(db, scope, point)
                    db.execute(
                        "INSERT OR IGNORE INTO point_versions VALUES(?,?,?,?,?,?)", (*identity, d)
                    )
                db.execute(
                    "INSERT INTO deployments VALUES(?,?,?,?,?,?,?,?, 'PREPARED',NULL)",
                    (*scope.key, revision, digest, canonical(graph.model_dump()), data, now_ms()),
                )
            try:
                result = self.node.deploy(scope, revision, remote, data, digest, in_place=in_place)
            except grpc.RpcError as e:
                if e.code() not in {
                    grpc.StatusCode.UNKNOWN,
                    grpc.StatusCode.UNAVAILABLE,
                    grpc.StatusCode.DEADLINE_EXCEEDED,
                    grpc.StatusCode.CANCELLED,
                }:
                    self._finish(scope, revision, "REJECTED", e.code().name)
                raise
            if result["revision"] != revision or result["digest"] != digest:
                raise Conflict("worker response does not match submitted plan")
            self._finish(scope, revision, "ACCEPTED")
            if not automatic:
                self.retries.pop(scope, None)
            return result

    def rollback(self, scope: Scope, revision: int, expected: int, *, in_place: bool = False):
        row = self.version(scope, revision)
        check(row["status"] == "ACCEPTED", "cannot roll back to a rejected revision")
        graph = Graph.model_validate_json(row["spec"])
        # Pinned source entries remain pinned. Re-registering a URI is a new
        # deployment, and must not be hidden by a legacy rollback operation.
        _, digest = compile_graph(graph, self.home, scope.tenant, revision)
        check(digest == row["digest"], "pinned source or artifact changed")
        return self.apply(scope.tenant, graph, expected, in_place=in_place)

    def stop(self, scope, expected):
        with self.lock:
            row = self._desired(scope)
            if not row or row["revision"] != expected:
                raise Conflict("stale stop")
            with database(self.db, write=True) as db:
                db.execute(
                    f"UPDATE desired SET target='STOPPED',updated_ms=? WHERE {SCOPE}",
                    (now_ms(), *scope.key),
                )
            actual = self.node.inspect(scope)
            if actual:
                if actual["revision"] != expected:
                    raise Conflict("worker revision changed")
                return self.node.stop(scope, expected)
            return {"revision": expected, "state": "STOPPED"}

    def _reconcile_graph(self, scope, row):
        actual = self.node.inspect(scope)
        revision = row["revision"]
        if row["target"] != "RUNNING":
            if actual and actual["state"] in ACTIVE and actual["revision"] == revision:
                self.node.stop(scope, revision)
            return
        saved = self.version(scope, revision)
        if actual and (actual["revision"] != revision or actual["digest"] != saved["digest"]):
            raise Conflict("desired revision differs from worker")
        if actual and actual["state"] in ACTIVE:
            # Always renew online graphs, even after an unsuccessful inspection.
            if actual.get("metrics", {}).get("analysis", {}).get("frames", 0) > 0:
                self.retries.pop(scope, None)
            if actual["lease_until_ms"] - now_ms() < 45_000:
                self.node.renew(scope, revision)
            return
        plan = json.loads(saved["plan"])
        restart = plan["live"] or any(s["loop"] for s in plan["sources"])
        if actual and actual["state"] == "EOS" and not restart:
            with database(self.db, write=True) as db:
                db.execute(
                    f"UPDATE desired SET target='COMPLETED',updated_ms=? WHERE {SCOPE}",
                    (now_ms(), *scope.key),
                )
            return
        if not restart:
            # Finite test runs are one-shot. A crashed replay can be explicitly
            # resubmitted under a new revision and never silently double-counts.
            with database(self.db, write=True) as db:
                db.execute(
                    f"UPDATE desired SET target='INTERRUPTED',updated_ms=? WHERE {SCOPE}",
                    (now_ms(), *scope.key),
                )
            return
        if actual and actual["state"] in ("EXPIRED", "FAILED", "STOPPED", "ROLLBACK_FAILED"):
            # Never turn a failing canary into a fresh candidate revision before
            # the watchdog can revert it. The lease loop must not take rollout_lock.
            with database(self.db) as db:
                observing = db.execute(
                    "SELECT body FROM rollouts WHERE tenant=? AND test=? AND state='OBSERVING'",
                    scope.key[:2],
                )
                for entry in observing:
                    t = json.loads(entry["body"])["targets"].get(scope.graph, {})
                    if t.get("stage") == "APPLIED" and t.get("candidate") == revision:
                        return
        if actual and actual["state"] == "EXPIRED":
            self.retries.pop(scope, None)
        failures, due = self.retries.get(scope, (0, 0))
        if time.monotonic() < due:
            raise Conflict("automatic recovery backing off")
        # Avoid rapid reallocation of decoders or TensorRT engines on a
        # persistent source/configuration failure. Manual revisions remain immediate.
        self.retries[scope] = (failures + 1, time.monotonic() + min(300, 5 * (2 ** min(failures, 6))))
        graph = Graph.model_validate_json(saved["spec"])
        data, digest = compile_graph(graph, self.home, scope.tenant, revision)
        check(digest == saved["digest"], "pinned deployment unavailable")
        if not actual:
            self.node.deploy(scope, revision, 0, data, digest)
        else:
            self.apply(scope.tenant, graph, revision, automatic=True)

    def reconcile_once(self):
        with self.lock:
            with database(self.db) as db:
                uncertain = db.execute("SELECT * FROM deployments WHERE status='PREPARED'").fetchall()
            for row in uncertain:
                scope = Scope(row["tenant"], bool(row["test"]), row["graph"])
                info = self.node.inspect(scope)
                if info and info["revision"] == row["revision"] and info["digest"] == row["digest"]:
                    self._finish(scope, row["revision"], "ACCEPTED")
                elif now_ms() - row["created_ms"] > 60000:
                    self._finish(scope, row["revision"], "REJECTED", "worker did not acknowledge")
            with database(self.db) as db:
                rows = db.execute(
                    "SELECT * FROM desired WHERE target IN ('RUNNING','STOPPED')"
                ).fetchall()
            for row in rows:
                scope = Scope(row["tenant"], bool(row["test"]), row["graph"])
                try:
                    self._reconcile_graph(scope, row)
                    self.errors.pop(scope, None)
                except (ValueError, Conflict, FileNotFoundError, grpc.RpcError) as e:
                    self.errors[scope] = type(e).__name__

    def start(self):
        def run():
            while not self.exit.is_set():
                try:
                    self.reconcile_once()
                except (grpc.RpcError, OSError, ValueError, Conflict) as e:
                    log.warning("reconciler unavailable (%s)", type(e).__name__)
                self.exit.wait(10)

        from .correlation import correlate
        from .rollout import watch_once

        def supervise():
            while not self.exit.is_set():
                try:
                    watch_once(self)
                except Exception:
                    log.exception("rollout supervision failed")
                self.exit.wait(2)

        self.watchdog = threading.Thread(target=supervise, name="canary-watch", daemon=True)
        self.watchdog.start()

        def correlate_loop():
            while not self.exit.is_set():
                try:
                    backlog = correlate(self.home)
                    self.exit.wait(0.025 if backlog else 0.5)
                except Exception:
                    log.exception("correlation failed")
                    self.exit.wait(3)

        self.correlator = threading.Thread(target=correlate_loop, name="correlation", daemon=True)
        self.correlator.start()
        self.thread = threading.Thread(target=run, name="node-lease", daemon=True)
        self.thread.start()

    def close(self):
        self.exit.set()
        if self.thread:
            self.thread.join(50)
        if self.correlator:
            self.correlator.join(10)
        if self.watchdog:
            self.watchdog.join(50)
        self.node.close()
