"""Canary and rollback tests. Only the tests marked gpu exercise real engines."""

import json
import os
import shutil
from pathlib import Path

import pytest
from aistation.assets import Change, ModelAsset, Provider, Ref
from aistation.catalog import Catalog
from aistation.compiler import register_source
from aistation.controller import Conflict, Controller
from aistation.journal import Scope
from aistation.rollout import Releases, Rollout, Step, watch_once
from aistation.schema import Graph
from conftest import ROOT
from test_catalog import register_model
from test_control import TestNode
from test_extensions import release
from test_hardware import BANK, camera, until
from test_hardware import daemon as daemon  # noqa: PLC0414


def proceed(manager, x, action="advance"):
    return manager.step(x["id"], Step(expected=x["version"], action=action, reason="contract test"))


def prepare(home, scene):
    ref = register_model(home, "second", "dfine", ["person"])
    node = TestNode()
    c = Controller(home, node)
    for name in ["east", "west"]:
        c.apply("lab", Graph.model_validate({**scene, "graph": name}), 0)
    r = Releases(
        c,
        "lab",
        True,
        lambda home, data, placement: {"artifact": json.loads(data)["models"][0]["artifact"]},
    )
    x = r.create(
        Rollout(
            id="ab",
            placement="base",
            provider=Provider(**ref.model_dump(), capability="object.person.detect"),
            groups=[[{"graph": g, "expected": 1}] for g in ("east", "west")],
            observe_ms=0,
        )
    )
    assert x["state"] == "READY" and len(x["warmups"]) == 1
    return node, c, r, x


def ok(node, key):
    node.owned[key]["metrics"] = {
        "analysis": {"frames_by_source": {"A": 42}},
        "sources": {"A": {"nvdec": True}},
    }


def test_group_guard_and_rollback_after_restart(home, scene):
    node, owner, r, first = prepare(home, scene)
    east, west = [Scope("lab", True, n) for n in ("east", "west")]
    observing = proceed(r, first)
    assert observing["state"] == "OBSERVING" and owner.version(west)["revision"] == 1
    with pytest.raises(Conflict):
        proceed(r, first)
    with pytest.raises(ValueError, match="incomplete"):
        proceed(r, observing)
    ok(node, east)
    again = Releases(Controller(home, node), "lab", True)
    next_group = proceed(again, again.get("ab"))
    assert next_group["group"] == 1 and owner.version(west)["revision"] == 2
    ok(node, west)
    done = proceed(again, next_group)
    assert done["state"] == "COMPLETE"
    rolled = proceed(again, done, "rollback")
    assert rolled["state"] == "ROLLED_BACK"
    for key in [east, west]:
        assert owner.version(key)["spec"] == owner.version(key, 1)["spec"]
        assert owner.version(key)["revision"] == 3


def test_canary_auto_rollback_and_guard_against_foreign_changes(home, scene):
    node, c, r, x = prepare(home, scene)
    y = proceed(r, x)
    key = Scope("lab", True, "east")
    node.owned[key]["state"] = "FAILED"
    result = proceed(r, y)
    assert result["state"] == "ROLLED_BACK"
    assert c.version(key)["revision"] == 3 and c.version(Scope("lab", True, "west"))["revision"] == 1


def test_rollback_never_overwrites_newer_graph(home, scene):
    _, c, r, x = prepare(home, scene)
    y = proceed(r, x)
    key = Scope("lab", True, "east")
    scene["graph"] = "east"
    scene["bindings"][0]["hits"] = 6
    c.apply("lab", Graph.model_validate(scene), 2)
    result = proceed(r, y, "rollback")
    assert result["state"] == "ROLLBACK_PENDING" and result["rollback_errors"] == ["east"]
    assert json.loads(c.version(key)["spec"])["bindings"][0]["hits"] == 6


def test_crash_after_node_acceptance_recovers_without_promotion(home, scene, monkeypatch):
    node, owner, r, first = prepare(home, scene)
    original = owner.apply

    def lost(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("injected crash")

    monkeypatch.setattr(owner, "apply", lost)
    with pytest.raises(RuntimeError, match="injected"):
        proceed(r, first)
    assert r.get("ab")["state"] == "APPLYING"
    next_owner = Controller(home, node)
    watch_once(next_owner)
    assert r.get("ab")["state"] == "ROLLED_BACK"
    assert next_owner.version(Scope("lab", True, "east"))["revision"] == 3
    assert next_owner.version(Scope("lab", True, "west"))["revision"] == 1
    watch_once(next_owner)
    assert next_owner.version(Scope("lab", True, "east"))["revision"] == 3


def test_failed_canary_not_redeployed_by_lease_reconciler(home, scene):
    scene["sources"][0]["ref"] = "cam2"
    node, owner, r, first = prepare(home, scene)
    proceed(r, first)
    key = Scope("lab", True, "east")
    node.owned[key]["state"] = "FAILED"
    owner.reconcile_once()
    assert owner.version(key)["revision"] == 2
    watch_once(owner)
    assert r.get("ab")["state"] == "ROLLED_BACK"
    assert owner.version(key)["revision"] == 3


def test_rollback_guard_pins_and_explicit_close(home, scene):
    ref = register_model(home, "first", "yolox", ["person"])
    scene["models"][0] = {
        "id": "base",
        "mode": "primary",
        "provider": {**ref.model_dump(), "capability": "object.person.detect"},
    }
    node, _, r, x = prepare(home, scene)
    cat = Catalog(home, "lab", True)

    def disable(obj):
        row = cat.get("model", obj)
        cat.change(
            "model",
            obj,
            Change(digest=row["digest"], expected="RELEASED", target="DISABLED", reason="test"),
        )

    with pytest.raises(ValueError, match="rollback window"):
        disable(Ref(id="second", version="v1"))
    with pytest.raises(Conflict, match="already in rollout"):
        r.create(Rollout.model_validate({**x["request"], "id": "overlap"}))
    for name in ("east", "west"):
        x = proceed(r, x)
        ok(node, Scope("lab", True, name))
    x = proceed(r, x)
    with pytest.raises(ValueError, match="rollback window"):
        disable(ref)
    x = proceed(r, x, "finalize")
    assert x["state"] == "FINALIZED"
    disable(ref)
    with pytest.raises(ValueError, match="closed"):
        proceed(r, x, "rollback")


@pytest.mark.parametrize("fault", ["source", "failed", "latency", "drops", "offline", "plugin"])
def test_watchdog_rolls_back_unhealthy_without_promotion(home, scene, monkeypatch, fault):
    from aistation import rollout

    node, c, r, x = prepare(home, scene)
    x = proceed(r, x)
    key = Scope("lab", True, "east")
    ok(node, key)
    state = node.owned[key]
    metrics = state["metrics"]
    if fault == "source":
        # A different source with enough frames must never satisfy this group.
        metrics["sources"] = {"B": {"nvdec": True}}
        metrics["analysis"]["frames_by_source"] = {"B": 42}
        with pytest.raises(ValueError, match="incomplete"):
            proceed(r, x)
        monkeypatch.setattr(rollout, "now_ms", lambda: x["observed_since"] + 90001)
    if fault == "failed":
        state["state"] = "FAILED"
    if fault == "latency":
        metrics["analysis"]["timing"] = {"mux_to_outbox": {"p95_us": 1000001}}
    if fault == "drops":
        metrics["sources"]["A"]["dropped_overload"] = 2
    if fault == "offline":
        metrics["sources"]["A"]["offline"] = True
    if fault == "plugin":
        metrics["analysis"]["rules"] = {"extensions": {"x": {"failures": 1}}}
    watch_once(c)
    assert r.get("ab")["state"] == "ROLLED_BACK"
    assert c.version(key)["revision"] == 3 and c.version(Scope("lab", True, "west"))["revision"] == 1


def real_asset(home, name, capability="object.person.detect"):
    c = Catalog(home, "lab", True)
    roots = [BANK, Path(os.getenv("AIS_VALIDATION_ROOT", ROOT / ".local/validation"))]
    for bank in roots:
        for path in (bank / "artifacts").glob("*/manifest.json"):
            e = json.loads(path.read_bytes())
            if e["id"] != name:
                continue
            dest = home / "artifacts" / path.parent.name
            if not dest.exists():
                shutil.copytree(path.parent, dest)
            obj = ModelAsset(
                id=name,
                version=e["version"],
                title=name,
                variants={"default": path.parent.name},
                capabilities={capability: "1"},
            )
            release(c, obj)
            return Provider(id=name, version=e["version"], capability=capability)
    pytest.fail("missing hardware validation engine: " + name)


@pytest.mark.gpu
@pytest.mark.live
def test_actual_hardware_canary_restore_and_missing_plugin(daemon, proof):
    home, worker = daemon
    initial = real_asset(home, "yolox-s")
    replacement = real_asset(home, "dfine-n")
    c = Controller(home)
    r = Releases(c, "lab", True)
    spec = Graph(
        graph="upgrade",
        sources=[{"id": "A", "ref": "local", "quality": {"sharpness": 0, "contrast": 0, "dark": 0}}],
        models=[{"id": "base", "mode": "primary", "provider": initial}],
        nodes=[{"op": "objects", "id": "people", "model": "base", "labels": ["person"]}],
        bindings=[{"id": "gate", "root": "people", "source": "A", "code": "IN"}],
    )
    key = Scope("lab", True, "upgrade")

    def frames():
        return c.status(key)["node"]["metrics"]["analysis"]["frames"]

    with camera(home) as uri:
        register_source(home, "lab", "local", uri, True)
        c.apply("lab", spec, 0)
        until(lambda: frames() > 2)
        req = Rollout(
            id="online",
            provider=replacement,
            placement="base",
            groups=[[{"graph": "upgrade", "expected": 1}]],
            min_frames_per_source=4,
            observe_ms=0,
            max_drops=10,
        )
        data = r.create(req)
        assert next(iter(data["warmups"].values()))["batches"] == [1]
        assert data["targets"]["upgrade"]["impact"]["action"] == "REBUILD"
        data = proceed(r, data)
        assert data["state"] == "OBSERVING", data
        until(lambda: frames() > 4)
        assert json.loads(c.version(key)["plan"])["models"][0]["engine"]["family"] == "dfine"
        complete = proceed(r, data)
        assert complete["state"] == "COMPLETE"
        from test_extensions import example

        plugin = example(home, "hands")
        bad = spec.model_dump()
        bad["nodes"].append(
            {"id": "bad", "op": "extension", "deps": ["people"], "call": {"plugin": plugin}}
        )
        bad["bindings"][0]["root"] = "bad"
        before = frames()
        with pytest.raises(ValueError, match="pose"):
            c.apply("lab", Graph.model_validate(bad), 2)
        until(lambda: frames() > before)
        assert c.version(key)["revision"] == 2
        package = next((home / "extensions/lab/test").glob("*/plugin.so"))
        package.write_bytes(b"corrupt plugin fixture")
        before = frames()
        with pytest.raises(ValueError, match="digest mismatch"):
            c.apply("lab", Graph.model_validate(bad), 2)
        until(lambda: frames() > before)
        assert c.version(key)["revision"] == 2
        rolled = proceed(r, complete, "rollback")
        assert rolled["state"] == "ROLLED_BACK"
        until(lambda: frames() > 2)
        assert c.version(key)["spec"] == c.version(key, 1)["spec"]
        assert worker.poll() is None
        # Inject an intentionally impossible latency limit. The independent
        # watchdog reverts only this candidate and never waits for promotion.
        retry = req.model_copy(deep=True, update={"id": "adverse", "max_p95_ms": 1})
        retry.groups[0][0].expected = 3
        observed = proceed(r, r.create(retry))
        assert observed["state"] == "OBSERVING"
        until(lambda: frames() > 4)
        c.start()
        until(lambda: r.get("adverse")["state"] == "ROLLED_BACK", timeout=30)
        assert c.version(key)["revision"] == 5
        assert c.version(key)["spec"] == c.version(key, 1)["spec"]
        until(lambda: frames() > 2)
        proof(
            before=initial.model_dump(),
            after=replacement.model_dump(),
            impact=data["targets"]["upgrade"]["impact"]["action"],
            manual=r.get("online")["state"],
            supervised=r.get("adverse")["state"],
            restored_revision=c.version(key)["revision"],
            bad_plugin_rejected=True,
        )
        c.stop(key, 5)
    c.close()
