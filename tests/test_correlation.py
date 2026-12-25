"""Persisted, bounded event-time joins. All journal fixtures are local test events."""

import json

import pytest
from aistation.assets import Change, Correlation
from aistation.catalog import Catalog
from aistation.controller import Controller
from aistation.correlation import correlate, results
from aistation.journal import Scope, database
from aistation.schema import Graph
from test_control import TestNode, add_event
from test_extensions import release
from test_hardware import daemon as daemon  # noqa: PLC0414

from tools.panel_fixture import graph as panel


def rule(**changes):
    return Correlation.model_validate(
        {
            "id": "pair",
            "version": "v1",
            "title": "entry pair",
            "code": "E2",
            "window_ms": 500,
            "lateness_ms": 200,
            "ports": [
                {"graph": name, "source": "A", "binding": "intrusion"} for name in ("east", "west")
            ],
            **changes,
        }
    )


def setup(home, scene):
    c = Controller(home, TestNode())
    for name in ("east", "west"):
        c.apply("lab", Graph.model_validate({**scene, "graph": name}), 0)
    return c, Catalog(home, "lab", True)


def emit(
    home,
    name,
    timestamp,
    *,
    tenant="lab",
    test=True,
    revision=1,
    session="one",
    source="A",
    binding="intrusion",
    kind="alarm",
    transition="OPEN",
    facts=None,
):
    event_id = f"{tenant}-{test}-{name}-{timestamp}-{session}-{binding}-{revision}-{transition}"
    add_event(home, Scope(tenant, test, name), event_id)
    with database(home / "events.db", write=True) as db:
        db.execute(
            """UPDATE events SET utc_ms=?,revision=?,source=?,session=?,binding=?,kind=?,transition=?,
            payload=? WHERE id=?""",
            (
                timestamp,
                revision,
                source,
                session,
                binding,
                kind,
                transition,
                json.dumps({"body": facts or {}}),
                event_id,
            ),
        )
    return event_id


def test_order_recovery_consumer_offset_and_reactivation(home, scene):
    _, cat = setup(home, scene)
    emit(home, "east", 994)
    ref = release(cat, rule(mode="sequence"))
    emit(home, "west", 1000)
    emit(home, "east", 1100, tenant="other")
    emit(home, "east", 1100, test=False)
    emit(home, "east", 1300)
    while correlate(home, 1):
        pass
    assert not results(home, "lab", True)["items"]
    emit(home, "west", 900)  # late
    emit(home, "west", 1400)
    assert correlate(home, 1)
    Controller(home, TestNode())  # recovery at persisted offset
    assert not correlate(home)
    out = results(home, "lab", True)
    assert out["rules"][0]["late"] == 1
    assert len(out["items"]) == 1
    assert [v["utc_ms"] for v in out["items"][0]["inputs"]] == [1300, 1400]
    assert not results(home, "lab", False)["items"]
    assert not results(home, "other", True)["items"]
    for target in ("DISABLED", "RELEASED"):
        row = cat.get("correlation", ref)
        cat.change(
            "correlation",
            ref,
            Change(expected=row["status"], target=target, digest=row["digest"], reason="test"),
        )
        emit(home, "east" if target == "DISABLED" else "west", 1480)
    correlate(home)
    assert not results(home, "lab", True, out["next"])["items"]


@pytest.mark.parametrize("reset", ["expired", "stream", "new_session", "revision", "closed", "stop"])
def test_continuity_required(home, scene, reset):
    c, cat = setup(home, scene)
    release(cat, rule())
    emit(home, "east", 800)
    correlate(home)
    if reset == "stream":
        emit(home, "east", 500, kind="stream", binding="health")
    if reset == "new_session":
        emit(home, "east", 850, binding="another", session="two")
    if reset == "revision":
        c.apply("lab", Graph.model_validate({**scene, "graph": "east"}), 1)
        emit(home, "east", 880, revision=1)
    if reset == "closed":
        emit(home, "east", 890, transition="RECOVER")
    if reset == "stop":
        c.stop(Scope("lab", True, "east"), 1)
    emit(home, "west", 1301 if reset == "expired" else 990)
    correlate(home)
    report = results(home, "lab", True)
    assert not report["items"]
    assert report["rules"][0]["active"] is (reset != "stop")


@pytest.mark.live
def test_two_independent_cameras_and_background_correlation(daemon, proof):
    from aistation.compiler import register_source
    from test_hardware import camera, live_graph, until

    home, _ = daemon
    owner = Controller(home)
    names = ("east", "west")
    with camera(home) as a, camera(home) as b:
        try:
            for name, uri in zip(names, (a, b), strict=True):
                register_source(home, "lab", name, uri, True)
                graph = live_graph()
                graph.graph = name
                graph.sources[0].ref = name
                graph.bindings[1].record = False
                graph.bindings[1].period_ms = 500
                owner.apply("lab", graph, 0)
            release(
                Catalog(home, "lab", True),
                rule(
                    ports=[
                        {"graph": n, "source": "feed", "binding": "inspect", "transitions": ["PULSE"]}
                        for n in names
                    ],
                    window_ms=2000,
                ),
            )
            owner.start()
            entries = until(lambda: results(home, "lab", True)["items"])
            assert {i["graph"] for i in entries[0]["inputs"]} == set(names)
            assert len({i["session"] for i in entries[0]["inputs"]}) == 2
            instants = [i["utc_ms"] for i in entries[0]["inputs"]]
            proof(sources=2, mode="all", span_ms=max(instants) - min(instants), window_ms=2000)
            for i in entries[0]["inputs"]:
                event = owner.journal.get(Scope("lab", True, i["graph"]), i["id"])
                assert event["binding"] == "inspect"
            for n in names:
                key = Scope("lab", True, n)
                assert owner.status(key)["node"]["metrics"]["sources"]["feed"]["nvdec"]
                owner.stop(key, 1)
        finally:
            owner.close()


def test_meter_threshold_and_incompatible_ports(home, scene):
    c, cat = setup(home, scene)
    spec = panel()
    spec["sources"][0]["ref"] = "cam1"
    c.apply("lab", Graph.model_validate(spec), 0)
    person = rule().ports[0].model_dump()
    pressure = {
        "graph": "panel",
        "source": "process",
        "binding": "pressure",
        "unit": "MPa",
        "transitions": ["GOOD"],
        "above": 0.7,
    }
    with pytest.raises(ValueError, match="incompatible"):
        release(cat, rule(id="bad", ports=[person, {**pressure, "unit": "bar"}]))
    release(cat, rule(ports=[person, pressure]))

    def meter(t, value, valid=True):
        return emit(
            home,
            "panel",
            t,
            kind="reading",
            source="process",
            binding="pressure",
            transition="GOOD" if valid else "INVALID",
            facts={"value": value, "unit": "MPa", "valid": valid},
        )

    meter(1000, 0.8)
    meter(1040, 0.0, False)
    emit(home, "east", 1050)
    meter(1090, 0.7)
    correlate(home)
    assert not results(home, "lab", True)["items"]
    last = meter(1170, 0.77)
    correlate(home)
    assert results(home, "lab", True)["items"][0]["inputs"][1]["id"] == last
