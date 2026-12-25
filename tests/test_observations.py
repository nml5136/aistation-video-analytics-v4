"""A03/A05/A07/A08/A13. Joins are typed, scoped, time-bounded and order independent."""

import copy
import json

import pytest
from aistation.compiler import compile_graph
from aistation.schema import Graph
from conftest import frame, item, manifest

from tools.panel_fixture import graph as panel


def combined(scene):
    src = panel()
    scene["points"] = [src["points"][i] | {"source": "A"} for i in (0, 2)]
    scene["nodes"] += [
        {"id": "pressure", "op": "reading", "point": "PI-101"},
        {"id": "indicator", "op": "device", "point": "HL-103"},
        {
            "id": "high",
            "op": "compare",
            "deps": ["pressure"],
            "unit": "MPa",
            "relation": "ge",
            "threshold": 0.8,
            "max_age_ms": 850,
        },
        {"id": "red", "op": "state_is", "deps": ["indicator"], "states": ["RED"], "max_age_ms": 850},
        {"id": "dwell", "op": "hold", "deps": ["area"], "hold_ms": 400, "hits": 3},
        {"id": "in_danger", "op": "gate", "deps": ["dwell", "high", "red"]},
    ]
    scene["bindings"] = [
        {"id": "alarm", "code": "COMBINED", "source": "A", "root": "in_danger", "recover_hits": 1},
        *[
            {"id": x, "source": "A", "code": "POINT", "root": x, "mode": "sample", "period_ms": 1000}
            for x in ("pressure", "indicator")
        ],
    ]
    return scene


def readings(value=0.9, state="RED"):
    return {
        "PI-101": {
            "point": "PI-101",
            "value": value,
            "valid": value is not None,
            "calibration": "r1",
            "unit": "MPa",
        },
        "HL-103": {"point": "HL-103", "state": state, "valid": True, "calibration": "r1", "unit": ""},
    }


def alarms(result):
    return [
        (a["transition"], a["frame"]["pts_ms"], a["subject"]) for a in result[0] if a["kind"] == "alarm"
    ]


def test_four_scenes_different_frequencies_and_identity(scene, replay):
    graph = combined(scene)
    frames = [
        frame(
            t,
            item(),
            item(0.95, w=0.08, track="other"),
            readings=readings(0.9 if t != 2000 else 0.6) if t % 1000 == 0 else {},
        )
        for t in range(0, 2400, 200)
    ]
    expected = [("OPEN", 400, "t1"), ("RECOVER", 2000, "t1")]
    result = replay(graph, frames)
    assert alarms(result) == expected
    body = next(e for e in result[0] if e["transition"] == "OPEN")["body"]
    assert body["conditions"][0]["age_ms"] == 400
    assert body["conditions"][1]["state"] == "RED"
    graph["bindings"].reverse()
    assert alarms(replay(graph, frames)) == expected


@pytest.mark.parametrize(
    "failure",
    ["identity", "unit", "invalid", "quality", "expired", "offline", "session", "switch", "left"],
)
def test_unknown_cannot_open_or_recover(scene, replay, failure):
    graph = combined(scene)
    data = readings()
    fs = [frame(0, item(), readings=data), frame(200, item()), frame(400, item())]
    if failure == "identity":
        data["PI-101"]["calibration"] = "other"
    elif failure == "unit":
        data["PI-101"]["unit"] = "kPa"
    elif failure == "invalid":
        data["PI-101"]["valid"] = False
    elif failure == "quality":
        fs[1]["faults"] = ["BLUR"]
    elif failure == "expired":
        graph["nodes"][4]["max_age_ms"] = 300
    elif failure == "offline":
        fs.insert(1, {"source": "A", "up": False, "utc_ms": 100})
    elif failure == "session":
        fs[1]["session"] = "other"
    elif failure == "switch":
        data["HL-103"]["state"] = "GREEN"
    else:
        fs[2] = frame(400, item(track="new"))
    assert not alarms(replay(graph, fs))
    failed = [
        frame(t, item(), readings=readings() if t == 0 else readings(None) if t == 1000 else {})
        for t in range(0, 1800, 200)
    ]
    assert alarms(replay(combined_for_failure(graph), failed)) == [("OPEN", 400, "t1")]


def combined_for_failure(graph):
    value = copy.deepcopy(graph)
    value["nodes"][4]["max_age_ms"] = 850
    return value


def test_rate_uses_sample_time_and_never_differences_invalid(scene, replay):
    g = combined(scene)
    g["nodes"][4].update(metric="rate", threshold=0.2)
    fs = []
    for t in range(0, 4600, 200):
        samples = [0.4, 0.8, None, 1.2, 1.3]
        fs.append(frame(t, item(), readings=readings(samples[t // 1000]) if not t % 1000 else {}))
    assert alarms(replay(g, fs)) == [("OPEN", 1000, "t1"), ("RECOVER", 4000, "t1")]


def test_slow_alarm_must_use_consecutive_acquisitions(scene, replay):
    graph = combined(scene)
    graph["nodes"][4].update(metric="rate", threshold=0.2)
    graph["nodes"][6].update(hits=1, hold_ms=0)
    graph["bindings"][0].update(period_ms=2000)

    def at(values):
        return alarms(
            replay(graph, [frame(i * 1000, item(), readings=readings(v)) for i, v in enumerate(values)])
        )

    assert at([0.1, None, 1.1]) == []
    assert at([0.1, 1.0, 1.1]) == []
    assert at([0.1, 0.2, 1.1]) == [("OPEN", 2000, "t1")]


def test_new_session_observes_first_due_sample(scene, replay):
    graph = combined(scene)
    graph["nodes"][6].update(hits=1, hold_ms=0)
    assert alarms(
        replay(
            graph,
            [
                frame(8000, item(), readings=readings(0.1)),
                frame(0, item(), readings=readings(1.1), session="two"),
            ],
        )
    ) == [("OPEN", 0, "t1")]


@pytest.mark.parametrize("error", ["unit", "reverse", "type", "source", "double"])
def test_bad_join_refused(home, scene, error):
    g = combined(scene)
    if error == "unit":
        g["nodes"][4]["unit"] = "bar"
    if error == "reverse":
        g["nodes"][-1]["deps"].reverse()
    if error == "type":
        g["nodes"][5]["deps"] = ["pressure"]
    if error == "source":
        g["points"][1]["source"] = "foreign"
    if error == "double":
        g["bindings"].append(g["bindings"][1] | {"id": "again"})
    with pytest.raises(ValueError):
        compile_graph(Graph.model_validate(g), home, "lab", 1)


def test_roi_parent_and_budget(home, scene, replay):
    scene["nodes"][0]["labels"] = ["car"]
    scene["models"].append(
        {
            "id": "parts",
            "mode": "object",
            "selector": {"labels": ["car"], "window": [0, 0.4, 1, 0.6]},
            "artifact": manifest(home, "plate", "yolo11", ["plate"]),
        }
    )
    scene["nodes"].append(
        {"id": "has_plate", "op": "roi", "label": "plate", "model": "parts", "deps": ["area"]}
    )
    scene["bindings"][0].update(root="has_plate", hold_ms=0, hits=1, recover_hits=1, recover_ms=0)
    car = item(label="car", attributes={"parts": {"evaluated": True}})
    other = item(label="car", track="t2", attributes={"parts": {"evaluated": True}})
    plate = item(label="plate", model="parts", track="", attributes={"parent": "t1"})
    frames = [
        frame(0, car, other, plate, evaluated=["base", "parts"]),
        frame(200, item(label="car"), other, evaluated=["base", "parts"]),
        frame(400, car, other, evaluated=["base", "parts"]),
    ]
    assert alarms(replay(scene, frames)) == [("OPEN", 0, "t1"), ("RECOVER", 400, "t1")]
    plan = json.loads(compile_graph(Graph.model_validate(scene), home, "lab", 1)[0])
    assert plan["models"][1]["selector"]["labels"] == ["car"]
    scene["models"][1]["selector"]["labels"] = ["plane"]
    with pytest.raises(ValueError, match="tracked ROI class"):
        compile_graph(Graph.model_validate(scene), home, "lab", 1)


@pytest.mark.parametrize("error", ["missing", "cycle", "non_detector", "target", "depth"])
def test_invalid_roi_dependencies(home, scene, error):
    current = None
    for i in range(5 if error == "depth" else 2):
        model = {
            "id": f"step{i}",
            "mode": "object",
            "artifact": manifest(
                home,
                f"cascade{i}",
                "imagenet" if i == 0 and error == "non_detector" else "xyxy",
                ["part"],
            ),
            "selector": {"labels": ["person" if not current else "part"], "via": current},
        }
        current = model["id"]
        scene["models"].append(model)
    if error == "missing":
        scene["models"][2]["selector"]["via"] = "bad"
    if error == "target":
        scene["models"][2]["selector"]["labels"] = ["person"]
    if error == "cycle":
        scene["models"][1]["selector"] = {"via": "step1", "labels": ["part"]}
    scene["nodes"].append(
        {"id": "child", "op": "roi", "model": current, "label": "part", "deps": ["area"]}
    )
    scene["bindings"][0]["root"] = "child"
    with pytest.raises(ValueError, match="ROI"):
        compile_graph(Graph.model_validate(scene), home, "lab", 1)


@pytest.mark.gpu
def test_shared_points_native_scheduler(tmp_path):
    from aistation.journal import Journal, Scope
    from test_hardware import run

    from tools.panel_fixture import create

    create(tmp_path)
    spec = panel()
    spec["nodes"] += [
        {
            "id": "ok",
            "op": "compare",
            "deps": ["dial"],
            "unit": "MPa",
            "max_age_ms": 1000,
            "relation": "gt",
            "threshold": 0.5,
        },
        {"id": "green", "op": "state_is", "deps": ["light"], "states": ["GREEN"], "max_age_ms": 500},
        {"id": "both", "op": "all", "deps": ["ok", "green"]},
    ]
    spec["bindings"].insert(
        0, {"id": "both", "root": "both", "source": "process", "code": "combined", "period_ms": 200}
    )
    run(tmp_path, spec)
    j = Journal(tmp_path)
    scope = Scope("lab", True, "panel")
    events = j.events(scope, limit=200)["items"]
    assert [(e["transition"], e["frame"]["pts_ms"]) for e in events if e["code"] == "combined"] == [
        ("OPEN", 0),
        ("RECOVER", 5200),
    ]
    assert sum(e["kind"] == "reading" for e in events) == 15
    trace = j.trace(scope, 0, 100)
    assert sum("PI-101" in row["facts"]["readings"] for row in trace) == 10
