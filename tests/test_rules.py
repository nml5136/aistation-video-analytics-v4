from __future__ import annotations

import copy

import pytest
from conftest import frame, item, manifest

from tools.panel_fixture import graph as panel


def transitions(events):
    return [(v["transition"], v["frame"]["pts_ms"]) for v in events]


def test_v01_tracking_dedup_and_gap(scene, replay):
    frames = [frame(t, item()) for t in range(0, 1200, 200)]
    frames += [frame(1000, item()), frame(800, item())]
    frames += [frame(t) for t in range(1200, 3400, 200)]
    frames += [frame(t, item()) for t in (3400, 3600, 4000, 4200, 4400, 4600, 4800)]
    events, metrics = replay(scene, frames)
    assert transitions(events) == [("OPEN", 800), ("RECOVER", 3200), ("OPEN", 4800)]
    assert metrics["late"] == 2 and metrics["gaps"] == 1
    assert events[0]["body"]["first_frame"]["pts_ms"] == 0
    assert events[0]["body"]["incident"] == events[1]["body"]["incident"]
    assert events[2]["id"] != events[0]["id"]
    assert replay(scene, frames)[0] == events


def test_exclusion_and_actors(scene, replay):
    scene["nodes"][-1]["exclude"] = [[[0.4, 0.45], [0.6, 0.45], [0.6, 0.88], [0.4, 0.88]]]
    frames = [frame(t, item()) for t in range(0, 2000, 200)]
    frames += [frame(t, item(0.7, track=str(t // 800))) for t in range(2000, 4600, 200)]
    assert not replay(scene, frames)[0]


def line(scene):
    scene["nodes"][-1] = {
        "id": "area",
        "op": "cross",
        "line": [[0.5, 0.2], [0.5, 0.8]],
        "deps": ["people"],
        "dedup_ms": 2000,
    }
    scene["bindings"] = [
        {
            "id": "cross",
            "source": "A",
            "root": "area",
            "code": "V02a",
            "mode": "pulse",
            "period_ms": 200,
            "max_gap_ms": 300,
        },
        {
            "id": "count",
            "source": "A",
            "root": "area",
            "code": "V02b",
            "mode": "counter",
            "period_ms": 200,
            "max_gap_ms": 300,
        },
    ]
    return scene


@pytest.mark.parametrize("touch,expected", [(0.83, 0), (0.77, 2), (0.8, 2)])
def test_v02_finite_segment(scene, replay, touch, expected):
    frames = [frame(0, item(0.4, 0.7)), frame(200, item(0.5, touch)), frame(400, item(0.6, 0.75))]
    result, _ = replay(line(scene), frames)
    assert len(result) == expected
    if expected:
        assert result[0]["body"]["intersection"] == [0.5, touch]


def test_v02_reverse_dedup_and_rearm(scene, replay):
    seq = [0.3, 0.5, 0.3, 0.7, 0.699, 0.3, 0.7, 0.3]
    result, _ = replay(line(scene), [frame(t * 200, item(x)) for t, x in enumerate(seq)])
    counts = [e for e in result if e["kind"] == "count"]
    assert transitions(counts) == [("INCREMENT", 600), ("INCREMENT", 1000)]
    assert [r["body"]["direction"] for r in counts] == ["negative", "positive"]
    assert all(r["body"]["delta"] == 1 for r in counts)


def test_direction_wrap(scene, replay):
    scene["nodes"].append(
        {
            "id": "east",
            "op": "direction",
            "deps": ["area"],
            "degrees": 359,
            "window_ms": 600,
            "distance": 0.08,
            "tolerance": 5,
        }
    )
    scene["bindings"] = [{"id": "e", "code": "V02c", "source": "A", "root": "east"}]
    fs = [frame(t * 200, item(0.2 + 0.04 * t, 0.75)) for t in range(6)]
    assert transitions(replay(scene, fs)[0]) == [("OPEN", 600)]


def test_v03_crowd_and_repeated_id(scene, replay):
    scene["nodes"].append({"id": "many", "op": "count", "deps": ["area"], "at_least": 3})
    scene["bindings"][0].update(root="many", code="V03b", recover_ms=400)
    fs = [frame(t, item(0.2), item(0.3), item(0.4)) for t in range(0, 1000, 200)]
    fs += [
        frame(t, *[item(0.2 + i * 0.2, track=str(i)) for i in range(3)]) for t in range(1000, 2000, 200)
    ]
    fs += [frame(t, item()) for t in range(2000, 2600, 200)]
    ev, _ = replay(scene, fs)
    assert transitions(ev) == [("OPEN", 1800), ("RECOVER", 2400)]
    assert ev[0]["body"]["count"] == 3


def test_v04_no_false_absence(scene, replay):
    scene["nodes"].append({"id": "away", "op": "count", "deps": ["area"], "at_least": 0, "at_most": 0})
    scene["bindings"][0].update(root="away", code="V04", recover_ms=0)
    fs = [frame(t) for t in range(0, 800, 200)]
    fs += [frame(t, faults=["dark"]) for t in range(800, 2000, 200)]
    fs += [frame(t, evaluated=[]) for t in range(2000, 3200, 200)]
    fs += [frame(t) for t in range(3200, 4200, 200)]
    fs += [frame(4200, item()), frame(4400, faults=["freeze"]), frame(4600, item()), frame(4800, item())]
    ev, metrics = replay(scene, fs)
    assert transitions(ev) == [("OPEN", 4000), ("RECOVER", 4800)]
    assert metrics["unavailable"] >= 12


def test_quality_reasons(home, scene, replay):
    scene.update(
        pipeline={"tracker": "off"},
        models=[],
        nodes=[{"id": "frame", "op": "quality"}, {"id": "stream", "op": "heartbeat"}],
        bindings=[
            {"id": "video", "source": "A", "root": "frame", "code": "V08a", "recover_hits": 2},
            {
                "id": "heartbeat",
                "source": "A",
                "root": "stream",
                "mode": "health",
                "code": "V08b",
                "evidence": False,
            },
        ],
    )
    fs = [frame(0, faults=["dark"]), frame(200, faults=["blur"]), frame(400), frame(600)]
    fs += [
        {"source": "A", "utc_ms": t, "up": up}
        for t, up in [(1000, False), (1200, False), (2000, True), (2100, True)]
    ]
    ev, _ = replay(scene, fs)
    assert transitions(ev) == [
        ("OPEN", 0),
        ("OPEN", 200),
        ("RECOVER", 600),
        ("RECOVER", 600),
        ("OPEN", 1000),
        ("RECOVER", 2000),
    ]
    assert ev[-1]["body"]["incident"] == ev[-2]["id"]


def test_ppe_shared_head_conflict_and_recovery(home, scene, replay):
    digest = manifest(home, "ppe", "fcos", ["helmet", "no_helmet", "vest", "no_vest"])
    scene["models"].append({"id": "ppe", "mode": "frame", "artifact": digest})
    scene["nodes"].append(
        {
            "id": "bare",
            "op": "associate",
            "deps": ["area"],
            "model": "ppe",
            "part": "head",
            "positive": "helmet",
            "negative": "no_helmet",
        }
    )
    scene["bindings"][0].update(root="bare", code="V05", hits=3, hold_ms=600, recover_ms=0)
    hat = item(0.5, 0.4, track="", h=0.08, w=0.08, model="ppe", label="helmet")
    bare = {**hat, "label": "no_helmet"}

    def f(t, *o):
        return frame(t, *o, evaluated=["base", "ppe"])

    fs = [f(t, item(0.49), item(0.51, track="t2"), bare) for t in range(0, 1200, 200)]
    fs += [f(t, item(), bare, hat) for t in range(1200, 2200, 200)]
    fs += [f(t, item(), bare) for t in range(2200, 3000, 200)]
    fs += [f(t, item()) for t in range(3000, 3800, 200)]
    fs += [f(3800, item(), hat), f(4000, item(), hat)]
    ev, _ = replay(scene, fs)
    assert transitions(ev) == [("OPEN", 2800), ("RECOVER", 4000)]
    assert ev[0]["body"]["association"]["label"] == "no_helmet"


def test_spatial_smoke_fire_independent(home, scene, replay):
    digest = manifest(home, "hazard", "fcos", ["smoke", "fire"])
    scene.update(
        models=[{"id": "hazard", "mode": "frame", "artifact": digest}],
        pipeline={"tracker": "off"},
        nodes=[],
        bindings=[],
    )
    for label in ["fire", "smoke"]:
        scene["nodes"].extend(
            [
                {"id": label, "op": "objects", "model": "hazard", "labels": [label]},
                {"id": label + "-areas", "deps": [label], "op": "clusters"},
            ]
        )
        scene["bindings"].append(
            {
                "id": label,
                "source": "A",
                "root": label + "-areas",
                "code": "V07a" if label == "smoke" else "V07b",
                "hits": 2,
            }
        )

    def h(x, label="smoke"):
        return item(x, 0.5, track="", label=label, model="hazard", w=0.12, h=0.13)

    fs = [
        frame(0, h(0.2), h(0.7), h(0.7, "fire"), evaluated=["hazard"]),
        frame(200, h(0.72), h(0.19), h(0.72, "fire"), evaluated=["hazard"]),
        frame(400, h(0.21), evaluated=["hazard"]),
        frame(600, h(0.22), evaluated=["hazard"]),
    ]
    ev, metrics = replay(scene, fs)
    assert sum(e["transition"] == "OPEN" for e in ev) == 3
    assert sum(e["transition"] == "RECOVER" for e in ev) == 2
    assert metrics["active"] == 1
    assert len({(r["binding"], r["subject"]) for r in ev}) == 3


def test_mixed_bindings_period_and_gaps(home, replay):
    spec = panel()
    spec["sources"][0]["ref"] = "cam1"

    def sample(t, dial):
        data = {}
        for point in spec["points"]:
            r = {"point": point["id"], "calibration": "r1", "unit": point["unit"], "valid": True}
            if point["id"] == "PI-101":
                r.update(value=dial, valid=dial is not None)
            elif point["id"] == "TI-102":
                r.update(value=-3.2)
            else:
                r.update(state="RED")
            data[point["id"]] = r
        return frame(t, source="process", readings=data)

    values = [0.78, 0.81, 0.82, 0.83, None, 0.74, 0.73, 0.74]
    spec["bindings"][0]["limits"].update(high=0.8)
    fs = [sample(i * 1000, v) for i, v in enumerate(values)]
    ev, _ = replay(spec, fs)
    limits = [e for e in ev if e["kind"] == "limit"]
    assert transitions(limits) == [("OPEN", 3000), ("RECOVER", 7000)]
    assert limits[0]["body"]["first_breach_frame"]["pts_ms"] == 1000
    assert limits[1]["body"]["incident"] == limits[0]["id"]
    assert len([e for e in ev if e["subject"] == "TI-102"]) == 4
    assert not any("value" in e["body"] for e in ev if e["transition"] == "INVALID")
    spec["points"].reverse()
    assert replay(spec, fs)[0] == ev
    delayed = [sample(0, 0.88), sample(3600000, 0.9)]
    assert not any(e["kind"] == "limit" for e in replay(spec, delayed)[0])
    limits = spec["bindings"][0]["limits"]
    limits.update(low=0.2, jump=0.5)
    fs = [sample(i * 1000, x) for i, x in enumerate([0, 0, 0, 0.9, None, None, None, None])]
    ev, _ = replay(spec, fs)
    assert [e["body"]["side"] for e in ev if e["kind"] == "limit"] == ["low"]
    assert len([e for e in ev if e["kind"] == "jump"]) == 1
    assert any(e["kind"] == "quality" and e["transition"] == "OPEN" for e in ev)


def test_composite_by_track(scene, replay):
    scene["nodes"] += [
        {
            "op": "inside",
            "id": "left",
            "deps": ["people"],
            "zone": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.9], [0.1, 0.9]],
        },
        {
            "op": "inside",
            "id": "right",
            "deps": ["people"],
            "zone": [[0.7, 0.1], [0.9, 0.1], [0.9, 0.9], [0.7, 0.9]],
        },
        {"op": "any", "id": "ends", "deps": ["left", "right"]},
        {"op": "all", "id": "gate", "deps": ["ends", "area"]},
    ]
    scene["bindings"][0]["root"] = "gate"
    fs = [frame(t, item(0.2), item(0.8, track="t2")) for t in range(0, 1000, 200)]
    assert len(replay(scene, fs)[0]) == 2
    other = copy.deepcopy(scene)
    other["nodes"][-2]["op"] = "all"
    assert not replay(other, fs)[0]


def test_stale_only_recovers_with_fresh_measurement(home, replay):
    spec = panel()
    spec["sources"][0]["ref"] = "cam1"
    spec["bindings"][0]["limits"]["stale_ms"] = 3000

    def read(t, value):
        return frame(
            t,
            source="process",
            utc_ms=t,
            live=True,
            readings={
                "PI-101": {
                    "point": "PI-101",
                    "calibration": "r1",
                    "unit": "MPa",
                    "valid": value is not None,
                    "value": value,
                }
            },
        )

    def clock(t, up):
        return {"source": "process", "utc_ms": t, "up": up}

    frames = [
        read(0, 0.4),
        clock(1000, False),
        clock(3000, False),
        clock(3500, True),
        read(4000, None),
        read(5000, 0.5),
    ]
    ev, _ = replay(spec, frames)
    stale = [e for e in ev if e["kind"] == "stale"]
    assert transitions(stale) == [("OPEN", 3000), ("RECOVER", 5000)]
    assert stale[1]["body"]["incident"] == stale[0]["id"]


def test_unconfirmed_tracker_is_not_empty(scene, replay):
    scene["nodes"].append({"id": "away", "op": "count", "deps": ["area"], "at_least": 0, "at_most": 0})
    scene["bindings"][0].update(root="away", code="V04")
    observations = [frame(t, item(0.4, track="", observed=False)) for t in range(0, 1200, 200)]
    assert not replay(scene, observations)[0]
    unattended = [frame(t, item(0.95, track="", observed=False, w=0.05)) for t in range(0, 1000, 200)]
    assert transitions(replay(scene, unattended)[0]) == [("OPEN", 800)]


def test_lamp_blink_requires_repeated_pattern_and_valid_sampling(home, replay):
    spec = panel()
    spec["sources"][0]["ref"] = "cam1"
    spec["points"][2]["device"]["blink"] = {"min_phase_ms": 300, "max_phase_ms": 700, "cycles": 2}
    spec["bindings"][2]["period_ms"] = 100

    def seq(series):
        frames = []
        for t, color in enumerate(series):
            reading = {
                "point": "HL-103",
                "calibration": "r1",
                "unit": "",
                "valid": color is not None,
                "state": color,
            }
            frames.append(frame(t * 100, source="process", readings={"HL-103": reading}))
        events, _ = replay(spec, frames)
        return [e for e in events if e["kind"] == "indicator" and e["transition"] != "CHANGE"]

    def times(colors):
        return [c for c in colors for _ in range(5)]

    blink = times(["RED", "OFF", "RED", "OFF", "RED"])
    ev = seq(blink + ["RED"] * 6)
    assert transitions(ev) == [("FLASH_START", 2100), ("FLASH_END", 2800)]
    assert ev[0]["body"]["period_ms"] == 1000
    assert transitions(seq(blink + [None]))[-1] == ("INTERRUPTED", 2500)
    assert not seq(times(["RED", "OFF", "GREEN", "OFF", "RED"]))
    assert not seq(times(["RED", "OFF", None, "OFF", "RED"]))
    spec["bindings"][2]["period_ms"] = 500
    with pytest.raises(ValueError, match="sampling"):
        seq(blink)
