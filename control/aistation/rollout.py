"""One owner per node. Staged graph-group releases with durable intent, CAS and guarded rollback."""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Annotated, Literal

import grpc
from fastapi import Depends
from pydantic import Field, model_validator

from .assets import FleetInstance, Provider
from .auth import Principal
from .catalog import Resolution, validate_pins
from .common import Name, Strict, canonical, check, identifier, now_ms
from .compiler import compile_graph
from .composition import instantiate
from .controller import Conflict
from .journal import ROOT, Scope, database
from .schema import Graph


class Target(Strict):
    graph: Name
    expected: int = Field(ge=1, lt=2**63)


class Rollout(Strict):
    id: Name
    placement: Name
    provider: Provider
    groups: list[Annotated[list[Target], Field(min_length=1, max_length=16)]] = Field(
        min_length=1, max_length=32
    )
    min_frames_per_source: int = Field(default=10, ge=1, le=1000000)
    max_drops: int = Field(default=0, ge=0, le=1000000)
    max_p95_ms: int = Field(default=1000, ge=1, le=60000)
    observe_ms: int = Field(default=5000, ge=0, le=86400000)
    readiness_timeout_ms: int = Field(default=90000, ge=1000, le=86400000)

    @model_validator(mode="after")
    def unique(self):
        names = [t.graph for g in self.groups for t in g]
        check(len(names) == len(set(names)) and len(names) <= 64, "duplicate graph or oversized rollout")
        return self


class Step(Strict):
    expected: int = Field(ge=1, lt=2**63)
    action: Literal["advance", "rollback", "finalize"]
    reason: str = Field(min_length=1, max_length=256)


def warm(home, data, placement):
    binary = Path(os.environ.get("AIS_BUILD", ROOT / "build")) / "ais-node"
    try:
        proc = subprocess.run(
            [binary, "warmup", identifier(placement)],
            input=data,
            capture_output=True,
            check=False,
            timeout=60,
            env={**os.environ, "AIS_HOME": str(home)},
        )
    except subprocess.TimeoutExpired as e:
        raise ValueError("TensorRT preflight timeout") from e
    check(proc.returncode == 0, "TensorRT preflight failed")
    return json.loads(proc.stdout.splitlines()[-1])


def substitute(home, tenant, graph, placement, provider):
    selected = next((v for v in graph.models if v.id == placement), None)
    check(selected is not None, "placement not in this graph")
    if selected.provider:
        check(
            (selected.provider.capability, selected.provider.contract)
            == (provider.capability, provider.contract),
            "provider contract differs from active placement",
        )
    if graph.instance:
        instance = graph.instance.model_copy(deep=True)
        members = instance.cameras.values() if isinstance(instance, FleetInstance) else (instance,)
        for member in members:
            if placement in member.providers:
                member.providers[placement] = provider
        return instantiate(Resolution(home, tenant, graph.test), instance)
    spec = graph.model_copy(deep=True)
    m = next(m for m in spec.models if m.id == placement)
    m.artifact = None
    m.provider = provider
    return Graph.model_validate(spec.model_dump())


def verdict(status, policy, expected_sources):
    if not status:
        return "WAIT"
    meta = status["metrics"]
    if status["state"] in ("FAILED", "EXPIRED", "STOPPED", "ROLLBACK_FAILED") or meta.get(
        "outbox", {}
    ).get("failed"):
        return "FAILED"
    if status["state"] not in ("RUNNING", "EOS"):
        return "WAIT"
    a = meta.get("analysis", {})
    sources = meta.get("sources", {})
    if set(sources) != set(expected_sources):
        return "WAIT"
    if any(v.get("offline") for v in sources.values()):
        return "FAILED"
    if any(v.get("dropped_overload", 0) > policy.max_drops for v in sources.values()):
        return "FAILED"
    if any(v["failures"] for v in a.get("rules", {}).get("extensions", {}).values()):
        return "FAILED"
    if a.get("timing", {}).get("mux_to_outbox", {}).get("p95_us", 0) > policy.max_p95_ms * 1000:
        return "FAILED"
    if any(
        not row.get("nvdec") or a.get("frames_by_source", {}).get(key, 0) < policy.min_frames_per_source
        for key, row in sources.items()
    ):
        return "FAILED" if status["state"] == "EOS" else "WAIT"
    return "OK"


class Releases:
    def __init__(self, owner, tenant, test, warmer=warm):
        self.owner = owner
        self.tenant = tenant
        self.test = test
        self.key = (tenant, int(test))
        self.warmer = warmer

    def scope(self, name):
        return Scope(self.tenant, self.test, name)

    def _save(self, data, state, message):
        old = data["version"]
        stamp = now_ms()
        data.update(state=state, version=old + 1, updated_ms=stamp)
        key = (*self.key, data["id"])
        with database(self.owner.db, write=True) as db:
            if old == 0:
                validate_pins(db, *self.key, data["reserved"])
                for graph, target in data["targets"].items():
                    current = db.execute(
                        "SELECT revision,target FROM desired WHERE tenant=? AND test=? AND graph=?",
                        (*self.key, graph),
                    ).fetchone()
                    if (
                        not current
                        or current["revision"] != target["before"]
                        or current["target"] != "RUNNING"
                    ):
                        raise Conflict("baseline changed during warmup")
                for row in db.execute(
                    "SELECT body FROM rollouts WHERE tenant=? AND test=? AND state IN ('READY','APPLYING','OBSERVING','ROLLING_BACK')",
                    self.key,
                ):
                    if set(data["targets"]).intersection(json.loads(row[0])["targets"]):
                        raise Conflict("graph already in rollout")
                change = db.execute(
                    "INSERT OR IGNORE INTO rollouts VALUES(?,?,?,?,?,?,?)",
                    (*key, 1, state, canonical(data), stamp),
                )
            else:
                change = db.execute(
                    "UPDATE rollouts SET version=?,state=?,body=?,updated_ms=? WHERE tenant=? AND test=? AND id=? AND version=?",
                    (old + 1, state, canonical(data), stamp, *key, old),
                )
            if change.rowcount != 1:
                raise Conflict("rollout changed or id already used")
            db.execute(
                "INSERT INTO rollout_history VALUES(?,?,?,?,?,?,?)",
                (*key, old + 1, state, message, stamp),
            )
        return data

    def get(self, name, *, audit=False):
        key = (*self.key, identifier(name))
        with database(self.owner.db) as db:
            row = db.execute(
                "SELECT body FROM rollouts WHERE tenant=? AND test=? AND id=?", key
            ).fetchone()
            if not row:
                raise FileNotFoundError("rollout not found")
            result = json.loads(row[0])
            if audit:
                result["history"] = [
                    dict(v)
                    for v in db.execute(
                        "SELECT version,state,message,updated_ms FROM rollout_history WHERE tenant=? AND test=? AND id=? ORDER BY version",
                        key,
                    )
                ]
            return result

    def list(self):
        with database(self.owner.db) as db:
            return [
                dict(v)
                for v in db.execute(
                    "SELECT id,state,version,updated_ms FROM rollouts WHERE tenant=? AND test=? ORDER BY updated_ms DESC LIMIT 100",
                    self.key,
                )
            ]

    def _candidate(self, req, t):
        old = self.owner.version(self.scope(t.graph), t.expected)
        check(old["status"] == "ACCEPTED", "only replace accepted releases")
        spec = Graph.model_validate_json(old["spec"])
        check(
            compile_graph(spec, self.owner.home, self.tenant, t.expected)[1] == old["digest"],
            "rollback baseline drift",
        )
        graph = substitute(self.owner.home, self.tenant, spec, req.placement, req.provider)
        preview = self.owner.validate(graph, self.tenant, t.expected)
        data, digest = compile_graph(graph, self.owner.home, self.tenant, preview["revision"])
        check(digest == preview["digest"], "preflight drift")
        return graph, preview, data

    def create(self, req):
        # Warm each GPU/engine once, before changing any of the active graphs.
        with self.owner.rollout_lock:
            checks = {}
            targets = {}
            pins = {}
            engines = {}
            for group in req.groups:
                for t in group:
                    scope = self.scope(t.graph)
                    desired = self.owner._desired(scope)
                    check(
                        desired and desired["target"] == "RUNNING" and desired["revision"] == t.expected,
                        "rollout needs active baseline",
                    )
                    graph, preview, data = self._candidate(req, t)
                    plan = json.loads(data)
                    model = next(m for m in plan["models"] if m["id"] == req.placement)
                    original = json.loads(self.owner.version(scope, t.expected)["plan"])
                    for chosen in (original, plan):
                        for entry in chosen.get("assets", []):
                            pins[entry["digest"]] = entry
                        for item in chosen["models"]:
                            engines[item["artifact"]] = {
                                "artifact": item["artifact"],
                                "provider": item.get("provider"),
                            }
                    prior = next(m for m in original["models"] if m["id"] == req.placement)
                    check(prior["artifact"] != model["artifact"], "identical engine")
                    check(
                        prior["engine"]["decoder"] == model["engine"]["decoder"]
                        or {prior["engine"]["decoder"], model["engine"]["decoder"]}
                        <= {"grid6", "xywh6", "xyxy6"},
                        "model output protocol changed",
                    )
                    key = f"{graph.gpu}:{model['artifact']}"
                    if key not in checks:
                        checks[key] = self.warmer(self.owner.home, data, req.placement)
                        check(
                            checks[key]["artifact"] == model["artifact"],
                            "preflight returned wrong artifact",
                        )
                    targets[t.graph] = {
                        "before": t.expected,
                        "preview": preview["digest"],
                        "candidate": preview["revision"],
                        "impact": preview["impact"],
                        "original_engine": prior["artifact"],
                        "warmup": key,
                        "stage": "PENDING",
                        "sources": [s["id"] for s in plan["sources"]],
                    }
            return self._save(
                {
                    "id": req.id,
                    "version": 0,
                    "request": req.model_dump(),
                    "group": 0,
                    "targets": targets,
                    "warmups": checks,
                    "reserved": {"assets": list(pins.values()), "models": list(engines.values())},
                },
                "READY",
                "all groups validated",
            )

    def _recover(self, info):
        # Reconstruct interrupted calls only if the exact candidate reached the journal.
        for name, t in info["targets"].items():
            scope = self.scope(name)
            if t["stage"] not in ("DEPLOYING", "RESTORING"):
                continue
            desired = self.owner._desired(scope)
            current = desired["revision"] if desired else 0
            if t["stage"] == "DEPLOYING":
                if current == t["before"]:
                    try:
                        row = self.owner.version(scope, t["candidate"])
                    except FileNotFoundError:
                        row = None
                    if row and row["status"] == "PREPARED":
                        raise Conflict("awaiting node reconciliation")
                    t["stage"] = "PENDING"
                elif (
                    current == t["candidate"]
                    and self.owner.version(scope, current)["digest"] == t["preview"]
                ):
                    t["stage"] = "APPLIED"
                else:
                    raise Conflict("rollout diverged")
            elif current == t["candidate"]:
                t["stage"] = "APPLIED"
            elif (
                current > t["candidate"]
                and self.owner.version(scope, current)["spec"]
                == self.owner.version(scope, t["before"])["spec"]
            ):
                t.update(stage="RESTORED", restored=current)
            else:
                raise Conflict("rollback diverged")

    def _rollback(self, info, reason):
        self._save(info, "ROLLING_BACK", reason)
        errors = []
        for name, t in reversed(list(info["targets"].items())):
            if t["stage"] != "APPLIED":
                continue
            scope = self.scope(name)
            try:
                with self.owner.lock:
                    active = self.owner._desired(scope)
                    if (
                        not active
                        or active["revision"] != t["candidate"]
                        or active["target"] != "RUNNING"
                    ):
                        raise Conflict("external deployment change")
                    check(
                        self.owner.version(scope, t["candidate"])["digest"] == t["preview"],
                        "candidate changed",
                    )
                    t["stage"] = "RESTORING"
                    self._save(info, "ROLLING_BACK", name)
                    result = self.owner.rollback(scope, t["before"], t["candidate"])
                    t.update(stage="RESTORED", restored=result["revision"])
            except (ValueError, FileNotFoundError, grpc.RpcError, Conflict):
                errors.append(name)
        info["rollback_errors"] = errors
        return self._save(info, "ROLLBACK_PENDING" if errors else "ROLLED_BACK", reason)

    def _observe(self, info, req):
        elapsed = max(0, now_ms() - info["observed_since"])
        ready = elapsed >= req.observe_ms
        for graph, t in info["targets"].items():
            if t["stage"] != "APPLIED":
                continue
            state = self.owner.status(self.scope(graph))
            if state["revision"] != t["candidate"] or state["target"] != "RUNNING":
                raise Conflict("graph ownership changed")
            node = state["node"]
            if node and node["digest"] != t["preview"]:
                raise Conflict("unexpected node digest")
            result = verdict(node, req, t["sources"])
            if result == "FAILED" or (result == "WAIT" and elapsed >= req.readiness_timeout_ms):
                return False, self._rollback(info, "failed health check: " + graph)
            ready &= result == "OK"
        return ready, None

    def step(self, name, cmd):
        with self.owner.rollout_lock:
            info = self.get(name)
            if info["version"] != cmd.expected:
                raise Conflict("stale rollout version")
            req = Rollout.model_validate(info["request"])
            check(info["state"] != "FINALIZED", "rollback window closed")
            if cmd.action == "finalize":
                check(info["state"] in ("COMPLETE", "ROLLBACK_PENDING"), "release not complete")
                return self._save(info, "FINALIZED", cmd.reason)
            self._recover(info)
            if cmd.action == "rollback":
                check(info["state"] != "ROLLED_BACK", "already rolled back")
                return self._rollback(info, cmd.reason)
            check(info["state"] in ("READY", "OBSERVING", "APPLYING"), "cannot advance rollout")
            if info["state"] == "OBSERVING":
                ready, rolled = self._observe(info, req)
                if rolled:
                    return rolled
                check(ready, "observation window incomplete")
                info["group"] += 1
                if info["group"] == len(req.groups):
                    return self._save(info, "COMPLETE", cmd.reason)
            self._save(info, "APPLYING", cmd.reason)
            try:
                for target in req.groups[info["group"]]:
                    record = info["targets"][target.graph]
                    if record["stage"] == "APPLIED":
                        continue
                    with self.owner.lock:
                        check(
                            self.owner._desired(self.scope(target.graph))["target"] == "RUNNING",
                            "baseline stopped",
                        )
                        graph, preview, _ = self._candidate(req, target)
                        check(record["preview"] == preview["digest"], "candidate changed since warmup")
                        record["stage"] = "DEPLOYING"
                        self._save(info, "APPLYING", target.graph)
                        self.owner.apply(
                            self.tenant, graph, target.expected, pinned_digest=record["preview"]
                        )
                        record["stage"] = "APPLIED"
            except (ValueError, FileNotFoundError, grpc.RpcError, Conflict) as error:
                self._recover(info)
                return self._rollback(info, "deployment rejected: " + type(error).__name__)
            info["observed_since"] = now_ms()
            return self._save(info, "OBSERVING", cmd.reason)


def watch_once(owner):
    """Fail closed. Background supervision never promotes a group."""
    with database(owner.db) as db:
        rows = db.execute(
            "SELECT tenant,test,id FROM rollouts WHERE state IN ('APPLYING','OBSERVING','ROLLING_BACK')"
        ).fetchall()
    for row in rows:
        manager = Releases(owner, row["tenant"], bool(row["test"]))
        try:
            with owner.rollout_lock:
                info = manager.get(row["id"])
                if info["state"] in ("APPLYING", "ROLLING_BACK"):
                    # The lock spans a whole action. An intermediate journal state
                    # visible under it is a previous interrupted call, not a new promotion.
                    manager._recover(info)
                    manager._rollback(info, "recovered interrupted operation")
                elif info["state"] == "OBSERVING":
                    try:
                        manager._observe(info, Rollout.model_validate(info["request"]))
                    except Conflict:
                        # Restore other targets that are still ours; leave any
                        # externally replaced graph alone and flag it for review.
                        manager._rollback(info, "graph ownership changed")
        except Conflict:
            # A deliberate, concurrent operator edit must never be overwritten.
            logging.getLogger(__name__).warning("rollout ownership changed for %s", row["id"])
        except (FileNotFoundError, grpc.RpcError, ValueError):
            logging.getLogger(__name__).exception("unable to check rollout %s", row["id"])


def register_rollout_api(app, owner, access, admin):
    def releases(p):
        return Releases(owner(), p.tenant, p.test)

    @app.get("/v4/rollouts")
    def list_rollouts(p: Principal = Depends(access)):
        return releases(p).list()

    @app.post("/v4/rollouts")
    def preview_rollout(payload: Rollout, p: Principal = Depends(admin)):
        return releases(p).create(payload)

    @app.get("/v4/rollouts/{name}")
    def inspect_rollout(name: str, p: Principal = Depends(access)):
        return releases(p).get(name, audit=True)

    @app.post("/v4/rollouts/{name}/steps")
    def advance_rollout(name: str, payload: Step, p: Principal = Depends(admin)):
        return releases(p).step(name, payload)
