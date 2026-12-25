import json

import pytest
from aistation.compiler import compile_graph
from aistation.presets import compose, read_mapping, resolve
from conftest import ROOT, frame, item, manifest

TEMPLATE = ROOT / "profiles/graphs/gate.yaml"
BUSINESS = ROOT / "profiles/business"


def gate(home, *features):
    digest = manifest(home, "base", "yolox", ["person", "truck", "car", "bus"])
    return compose(
        home, TEMPLATE, [BUSINESS / (f + ".yaml") for f in features], ["scene=" + digest], ["gate=cam1"]
    )


def test_composition_and_ambiguity(home):
    spec = gate(home, "procedure")
    plan = json.loads(compile_graph(spec, home, "lab", 1)[0])
    assert len(plan["bindings"]) == 12 and len(plan["models"]) == 1
    assert resolve(home, "base") == spec.models[0].artifact
    manifest(home, "base", "yolox", ["person"])
    with pytest.raises(ValueError, match="exactly one"):
        resolve(home, "base")
    with pytest.raises(ValueError, match="missing binding"):
        gate(home, "ppe")
    with pytest.raises(ValueError, match="duplicate"):
        gate(home, "procedure", "procedure")
    bad = home / "bad.yaml"
    bad.write_text("graph: red\ngraph: green\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_mapping(bad)
    bad.write_text("test: false\n")
    with pytest.raises(ValueError, match="append"):
        compose(home, TEMPLATE, [bad], [], [])


def test_all_business_templates(home):
    options = []
    for k, family, labels in [
        ("scene", "yolox", ["person", "bus", "car", "truck"]),
        ("ppe", "fcos", ["helmet", "no_helmet", "vest", "no_vest"]),
        ("pose", "simcc", list(map(str, range(17)))),
        ("hazard", "yolo11", ["smoke", "fire"]),
        ("cigarette", "fcos", ["cigarette"]),
        ("uniform", "fcos", ["uniform", "no_uniform"]),
        ("phone", "fcos", ["cell_phone"]),
        ("material", "dfine", ["obstacle"]),
    ]:
        options.append(k + "=" + manifest(home, k, family, labels))
    spec = compose(home, TEMPLATE, sorted(BUSINESS.glob("*.yaml")), options, ["gate=cam1"])
    plan = json.loads(compile_graph(spec, home, "lab", 1)[0])
    assert {b["code"] for b in plan["bindings"]} >= {"X01", "X02", "X07", "V05", "V06b", "V07a", "W01"}
    assert len(plan["models"]) == 8


def test_sequence_requires_new_person_and_persistent_departure(home, replay):
    spec = gate(home, "procedure").model_dump()
    car = item(model="scene", label="truck", track="truck")
    staff = item(model="scene")

    def frames(items):
        return [frame(i * 200, *obs, source="gate", evaluated=["scene"]) for i, obs in enumerate(items)]

    def observed(items):
        ev, _ = replay(spec, frames(items))
        return [e for e in ev if e["code"] == "W01"]

    assert not observed([[], [car], [car, staff], [staff]])
    ev = observed([[], [car], [car, staff], [staff], [car, staff], [staff], [staff]])
    assert [(e["body"]["result"], e["frame"]["pts_ms"]) for e in ev] == [("COMPLETED", 1200)]
    assert ev[0]["body"]["steps"][0]["actors"] == ["truck"]
    assert ev[0]["body"]["steps"][1]["actors"] == ["t1"]
    for case in ([[], [car], [], []], [[staff], [staff, car], [staff, car], [staff], [staff]]):
        assert [e["body"]["result"] for e in observed(case)] == ["MISSING_STEP"]


def test_session_boundary_interrupts_track_incident(scene, replay):
    frames = [frame(t, item(), session=s) for s in ("first", "second") for t in range(0, 1000, 200)]
    ev, _ = replay(scene, frames)
    assert [e["transition"] for e in ev] == ["OPEN", "INTERRUPTED", "OPEN"]
    assert ev[1]["body"]["incident"] == ev[0]["id"] != ev[2]["id"]


def test_hold_does_not_bridge_missing_subject(scene, replay):
    scene["nodes"].append({"id": "held", "op": "hold", "deps": ["area"], "hold_ms": 400})
    scene["bindings"][0].update(root="held", hold_ms=0, hits=1, max_gap_ms=500)
    frames = [frame(0, item()), frame(200), frame(400, item()), frame(600, item()), frame(800, item())]
    ev, _ = replay(scene, frames)
    assert [e["frame"]["pts_ms"] for e in ev] == [800]


def test_fleet_uses_one_placement_and_stable_binding_identity(home):
    from aistation.compiler import register_source
    from aistation.presets import fleet

    west = gate(home, "procedure")
    west.sources[0].ref = "cam2"
    register_source(home, "lab", "east", "rtsp://example.invalid/east", True)
    east = west.model_copy(deep=True)
    east.sources[0].ref = "east"
    single = fleet("yard", {"west": west}, 8)
    combined = fleet("yard", {"west": west, "east": east}, 8)
    assert len(combined.models) == 1 and len(combined.nodes) == len(west.nodes)
    assert len(combined.bindings) == 2 * len(west.bindings)
    assert combined == fleet("yard", {"east": east, "west": west}, 8)

    def signatures(graph):
        plan = json.loads(compile_graph(graph, home, "lab", 1)[0])
        return {b["id"]: b["fingerprint"] for b in plan["bindings"] if b["source"] == "west"}

    assert signatures(single) == signatures(combined)
    inside = next(n for n in east.nodes if n.id == "process")
    inside.zone[1] = (0.85, 0.2)
    varied = fleet("yard", {"west": west, "east": east}, 8)
    assert len(varied.nodes) > len(combined.nodes)
    assert signatures(single) == signatures(varied)
    assert west.graph == "gate" and west.bindings[0].id == "enter"


def test_fleet_keeps_instrument_rates_and_camera_scope(home):
    from aistation.compiler import register_source
    from aistation.presets import fleet
    from aistation.schema import Graph

    from tools.panel_fixture import graph

    door = gate(home)
    panel = Graph.model_validate(graph())
    register_source(home, "lab", "panel-fixture", (home / "clip.mp4").resolve().as_uri(), True)
    with pytest.raises(ValueError, match="duplicate physical"):
        compile_graph(fleet("station", {"camera": door, "field": panel}), home, "lab", 1)
    other = home / "other.mp4"
    other.write_bytes(b"independent test clip")
    register_source(home, "lab", "panel-fixture", other.as_uri(), True, True)
    grouping = fleet("station", {"camera": door, "field": panel})
    compiled = json.loads(compile_graph(grouping, home, "lab", 1)[0])
    assert compiled["models"][0]["sources"] == ["camera"]
    assert compiled["points"]["PI-101"]["source"] == "field"
    assert {s["id"]: s["period_ms"] for s in compiled["sources"]} == {"field": 500, "camera": 200}
    with pytest.raises(ValueError, match="point IDs"):
        fleet("station", {"cam1": panel, "cam2": panel})
    with pytest.raises(ValueError, match="one source"):
        fleet("station", {"pair": grouping})


def test_fleet_rejects_incompatible_camera_definitions(home):
    from aistation.presets import fleet

    door = gate(home)
    extra = door.model_copy(deep=True)
    extra.sources[0].ref = "cam2"
    extra.models[0].artifact = "1" * 64
    with pytest.raises(ValueError, match="placement conflict"):
        fleet("station", {"a": door, "b": extra})
    extra.models[0].artifact = door.models[0].artifact
    extra.pipeline.tracker = "nvsort"
    with pytest.raises(ValueError, match="one tracker"):
        fleet("station", {"a": door, "b": extra})
    extra.gpu = 1
    with pytest.raises(ValueError, match="different GPU"):
        fleet("station", {"a": door, "b": extra})
    extra.gpu = 0
    extra.nodes[0].deps = ["process"]
    with pytest.raises(ValueError, match="cyclic"):
        fleet("station", {"a": extra})
