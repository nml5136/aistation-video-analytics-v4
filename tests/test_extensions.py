"""Native SDK process and packaging tests (A04, A06, A12)."""

import time

import pytest
from aistation.assets import Change, Ref, adapter
from aistation.catalog import Catalog, install_plugin
from aistation.common import hash_file
from aistation.compiler import compile_graph
from aistation.presets import read_mapping
from aistation.schema import Graph
from conftest import BUILD, ROOT, frame, item, manifest


def release(catalog, item):
    row = (
        item
        if isinstance(item, dict) and "digest" in item
        else catalog.register(adapter.validate_python(item))
    )
    ref = Ref(id=row["id"], version=row["version"])
    for target in ["VALIDATED", "RELEASED"]:
        row = catalog.change(
            row["kind"],
            ref,
            Change(digest=row["digest"], expected=row["status"], target=target, reason="fixture"),
        )
    return ref


def example(home, name):
    c = Catalog(home, "lab", True)
    file = BUILD / "plugins" / (name + ".so")
    desc = read_mapping(ROOT / "plugins" / name / "manifest.yaml")
    reg = install_plugin(c, desc, file, hash_file(file))
    return release(c, reg).model_dump()


def hands(home, scene):
    plugin = example(home, "hands")
    scene["models"].append(
        {
            "id": "pose",
            "artifact": manifest(home, "body", "simcc", [str(k) for k in range(17)]),
            "mode": "person",
        }
    )
    scene["nodes"].append(
        {"id": "raised", "op": "extension", "deps": ["area"], "pose": "pose", "call": {"plugin": plugin}}
    )
    scene["bindings"] = [
        {"id": "both", "code": "EX", "root": "raised", "source": "A", "recover_hits": 1}
    ]
    return plugin


def test_track_plugin_state_and_gap(home, scene, replay):
    hands(home, scene)

    def person(key, y=0.3):
        joints = [[0.5, 0.5, 0.95] for _ in range(17)]
        joints[9][1] = joints[10][1] = y
        return item(track=key, pose=joints, attributes={"pose": {"joints": 17}})

    frames = [
        frame(t, person("p"), person("q", 0.65), evaluated=["base", "pose"]) for t in [0, 600, 800]
    ]
    frames.extend(
        [frame(1000, item(track="p")), frame(1200, person("p", 0.8), evaluated=["base", "pose"])]
    )
    events, metrics = replay(scene, frames)
    assert [(e["subject"], e["transition"], e["frame"]["pts_ms"]) for e in events] == [
        ("p", "OPEN", 800),
        ("p", "RECOVER", 1200),
    ]
    assert events[0]["body"]["extension"]["facts"] == {"hits": 2, "raised": True}
    assert next(iter(metrics["extensions"].values())) == {"calls": 4, "failures": 0, "skipped": 0}


def test_plugin_registration_and_drift(home, scene):
    c = Catalog(home, "lab", True)
    path = BUILD / "plugins/hands.so"
    desc = read_mapping(ROOT / "plugins/hands/manifest.yaml")
    with pytest.raises(ValueError, match="digest"):
        install_plugin(c, desc, path, "0" * 64)
    with pytest.raises(ValueError, match="port mismatch"):
        install_plugin(c, desc | {"version": "0"}, path, hash_file(path))
    plugin = hands(home, scene)
    graph = Graph.model_validate(scene)
    call = graph.nodes[-1].call
    call.params["frames"] = 0
    with pytest.raises(ValueError, match="bounds"):
        compile_graph(graph, home, "lab", 1)
    call.params.clear()
    d = c.get("plugin", Ref(**plugin))["digest"]
    (home / "extensions/lab/test" / d / "plugin.so").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="digest"):
        compile_graph(graph, home, "lab", 1)
    with pytest.raises(FileNotFoundError):
        Catalog(home, "other", True).get("plugin", Ref(**plugin))


@pytest.mark.parametrize("fault", ["crash", "timeout", "bad-subject"])
def test_plugin_crash_and_timeout_do_not_block_other_rules(home, scene, replay, fault):
    file = BUILD / "libais-fault-fixture.so"
    c = Catalog(home, "lab", True)
    desc = {
        "abi": "ais-extension/1",
        "id": "failure",
        "version": "1",
        "input": "track",
        "output": "predicate",
        "title": "test",
        "timeout_ms": 20,
        "parameters": {
            "hang": {"type": "boolean", "title": "timeout"},
            "malformed": {"type": "boolean", "title": "bad reply"},
        },
    }
    plug = release(c, install_plugin(c, desc, file, hash_file(file)))
    scene["nodes"].append(
        {
            "id": "broken",
            "op": "extension",
            "deps": ["area"],
            "call": {
                "plugin": plug,
                "params": {"hang": fault == "timeout", "malformed": fault == "bad-subject"},
            },
        }
    )
    scene["bindings"].append({"id": "ext", "source": "A", "root": "broken", "code": "BROKEN"})
    start = time.monotonic()
    events, metrics = replay(scene, [frame(i * 200, item()) for i in range(8)])
    assert time.monotonic() - start < 3
    assert [e["binding"] for e in events] == ["intrusion"]
    assert list(metrics["extensions"].values()) == [{"calls": 1, "failures": 1, "skipped": 7}]


@pytest.mark.gpu
def test_real_level_meter_extension(tmp_path, monkeypatch, proof):
    from aistation.journal import Journal, Scope
    from PIL import ImageDraw
    from test_hardware import run

    from tools import panel_fixture

    original = panel_fixture.target

    def target(t):
        im = original(t)
        draw = ImageDraw.Draw(im)
        draw.rectangle((112, 122, 239, 321), fill=(245, 245, 245))
        if t != 4:
            height = 60 if t < 4 else 150
            draw.rectangle((112, 322 - height, 239, 321), fill=(15, 42, 230))
        return im

    monkeypatch.setattr(panel_fixture, "target", target)
    panel_fixture.create(tmp_path)
    plug = example(tmp_path, "level")
    point = {
        "id": "level",
        "kind": "extension",
        "version": "v1",
        "source": "process",
        "unit": "%",
        "minimum": 0,
        "maximum": 100,
        "quad": panel_fixture.quad(112, 122, 128, 200),
        "width": 128,
        "height": 200,
        "output": "measurement",
        "extension": {"plugin": plug},
    }
    spec = panel_fixture.graph()
    spec.update(
        points=[point],
        nodes=[{"op": "reading", "id": "sample", "point": "level"}],
        bindings=[
            {
                "root": "sample",
                "id": "water",
                "code": "I11",
                "source": "process",
                "mode": "sample",
                "period_ms": 1000,
            }
        ],
    )
    metrics = run(tmp_path, spec)
    assert metrics["sources"]["process"]["nvdec"]
    assert next(iter(metrics["analysis"]["rules"]["extensions"].values()))["calls"] == 9
    samples = Journal(tmp_path).events(Scope("lab", True, "panel"))["items"]
    assert len(samples) == 10
    assert samples[4]["transition"] == "INVALID" and "value" not in samples[4]["body"]
    assert all(
        abs(e["body"]["value"] - (30 if i < 4 else 75)) < 1.1 for i, e in enumerate(samples) if i != 4
    )
    assert all(e["body"].get("plugin") for e in samples if e["transition"] == "GOOD")
    proof(
        sample_values=[e["body"].get("value") for e in samples],
        nvdec=True,
        calibration="synthetic column",
    )
