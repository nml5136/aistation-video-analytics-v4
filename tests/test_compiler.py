import copy
import json

import pytest
from aistation.common import canonical, sha
from aistation.compiler import compile_graph, register_source
from aistation.models import load_engine
from aistation.schema import Graph
from conftest import manifest
from pydantic import ValidationError

from tools.panel_fixture import graph as panel


def compile_it(home, scene):
    return compile_graph(Graph.model_validate(scene), home, "lab", 1)


def test_immutable_plan(home, scene):
    original = Graph.model_validate(scene)
    a, d = compile_it(home, scene)
    b, e = compile_graph(Graph.model_validate_json(original.model_dump_json()), home, "lab", 1)
    assert a == b and d == e == sha(a)
    assert b"file:///" not in a and b"clip.mp4" not in a
    source = home / "sources/lab/cam1.json"
    source.write_bytes(source.read_bytes() + b"\n")
    assert d != compile_it(home, scene)[1]


def test_canonical_footprint(home, scene):
    scene["sources"][0]["quality"] = {"dark": 0, "contrast": 0}
    other = copy.deepcopy(scene)
    other["sources"][0]["quality"] = {"dark": 0.0, "contrast": 0.0, "bright": 245.0}
    assert compile_it(home, scene) == compile_it(home, other)


def test_pinned_engine(home, scene):
    digest = scene["models"][0]["artifact"]
    base = home / "artifacts" / digest
    row = load_engine(home, digest)
    assert row.decoder == "grid6"
    file = base / "model.engine"
    file.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="engine digest"):
        compile_it(home, scene)
    (base / "manifest.json").write_bytes((base / "manifest.json").read_bytes() + b" ")
    with pytest.raises(ValueError, match="manifest"):
        compile_it(home, scene)


@pytest.mark.parametrize(
    "error",
    [
        "cycle",
        "no_source",
        "class",
        "twice",
        "danger",
        "missing",
        "box",
        "threshold",
        "not_scheduled",
        "unused",
        "gap",
        "too_large",
        "empty",
        "primary",
        "wrong_mode",
        "file_record",
        "outside",
        "undefined",
    ],
)
def test_invalid_graph(home, scene, error):
    if error == "cycle":
        scene["nodes"][-1]["deps"] = ["area"]
    if error == "no_source":
        scene["bindings"][0]["source"] = "unknown"
    if error == "class":
        scene["nodes"][0]["labels"] = ["forklift"]
    if error == "twice":
        scene["sources"].append({"id": "B", "ref": "cam1"})
    if error == "danger":
        scene["models"][0]["artifact"] = "../../models/model.engine"
    if error == "missing":
        scene["nodes"][-1]["deps"] = []
    if error == "box":
        scene["nodes"][-1]["zone"] = [[0, 0], [0.8, 1], [1, 0], [0, 1]]
    if error == "threshold":
        scene["nodes"][0]["score"] = 0.1
    if error == "not_scheduled":
        scene["bindings"][0]["schedule"] = [{"start": 10, "end": 10}]
    if error == "unused":
        scene["nodes"].append({"id": "unbound", "op": "inspect"})
    if error == "gap":
        scene["bindings"][0]["max_gap_ms"] = 10
    if error == "too_large":
        scene["pipeline"] = {"queue": 1024}
    if error == "empty":
        scene["models"] = []
    if error == "primary":
        scene["models"][0]["mode"] = "frame"
    if error == "wrong_mode":
        scene["bindings"][0]["mode"] = "sample"
    if error == "file_record":
        scene["bindings"][0]["record"] = True
    if error == "outside":
        scene["graph"] = "../etc"
    if error == "undefined":
        scene["nodes"][0]["code"] = "open()"
    with pytest.raises((ValidationError, ValueError)):
        compile_it(home, scene)


def test_wrong_tenant_and_uri(home, scene):
    with pytest.raises((ValueError, FileNotFoundError)):
        compile_graph(Graph.model_validate(scene), home, "other", 1)
    with pytest.raises(ValueError):
        register_source(home, "lab", "bad", "https://example.org/video", True)
    with pytest.raises(ValueError):
        register_source(home, "lab", "bad", "rtsp://localhost/\n", True)
    scene["test"] = False
    with pytest.raises((ValueError, FileNotFoundError)):
        compile_it(home, scene)
    scene["test"] = True
    register_source(home, "lab", "unsafe", "rtsp://example.invalid/prod", False)
    scene["sources"][0]["ref"] = "unsafe"
    with pytest.raises(ValueError, match="namespace"):
        compile_it(home, scene)


def test_no_direct_smoking_release(home, scene):
    scene["test"] = False
    register_source(home, "lab", "prod", "rtsp://127.0.0.1/stream", False)
    scene["sources"][0]["ref"] = "prod"
    digest = manifest(home, "classifier", "imagenet", ["non_smoking", "smoking"])
    scene["models"].append({"id": "cue", "mode": "person", "artifact": digest})
    scene["nodes"].append(
        {"id": "smoking", "op": "attribute", "model": "cue", "label": "smoking", "deps": ["area"]}
    )
    scene["bindings"][0].update(code="X01", root="smoking")
    path = home / "approvals/lab/models"
    path.mkdir(parents=True)
    proof = path.parent / "reports" / sha(b"test")
    proof.parent.mkdir()
    proof.write_bytes(b"test")
    for model in scene["models"]:
        digest = model["artifact"]
        (path / (digest + ".json")).write_bytes(
            canonical(
                {
                    "digest": digest,
                    "decision": "approved",
                    "reviewer": "fixture",
                    "tenant": "lab",
                    "kind": "models",
                    "report_sha": sha(b"test"),
                }
            )
        )
    with pytest.raises(ValueError, match="pose"):
        compile_it(home, scene)


def test_same_model_different_business(home, scene):
    scene["bindings"].append(
        {"id": "dwell", "code": "V03a", "root": "area", "source": "A", "period_ms": 500, "hold_ms": 5000}
    )
    data, _ = compile_it(home, scene)
    d = json.loads(data)
    assert len(d["models"]) == len(d["sources"]) == 1
    assert d["models"][0]["period_ms"] == d["sources"][0]["period_ms"] == 200
    scene["bindings"][1]["hold_ms"] = 6000
    changed = json.loads(compile_it(home, scene)[0])
    assert d["bindings"][0]["fingerprint"] == changed["bindings"][0]["fingerprint"]
    assert d["bindings"][1]["fingerprint"] != changed["bindings"][1]["fingerprint"]


@pytest.mark.parametrize(
    "case",
    ["quad", "duplicate", "span", "order", "negative", "fraction", "unit", "source", "kind", "moved"],
)
def test_calibration_gates(home, case):
    spec = panel()
    spec["sources"][0]["ref"] = "cam1"
    p, d, _ = spec["points"]
    if case == "quad":
        p["quad"] = [[0, 0], [1, 0], [0.4, 0.2], [0, 1]]
    elif case == "duplicate":
        d["id"] = p["id"]
    elif case == "span":
        p["analog"]["ticks"] = [[0, 1], [360, 2]]
    elif case == "order":
        p["analog"]["ticks"] = [[0, 1], [90, 0]]
    elif case == "negative":
        p["scale"] = -1
    elif case == "fraction":
        d["digital"]["dot"] = None
    elif case == "unit":
        p["unit"] = " "
    elif case == "source":
        p["source"] = "another-camera"
    elif case == "kind":
        p["kind"] = "digital"
    elif case == "moved":
        d["digital"]["digits"].reverse()
    with pytest.raises(ValueError):
        compile_it(home, spec)


def test_release_report_cannot_drift(home, scene):
    from aistation.release import import_receipt

    digest = scene["models"][0]["artifact"]
    report = home / "score.json"
    report.write_bytes(b"test-only receipt evidence")
    doc = {
        "tenant": "lab",
        "kind": "models",
        "digest": digest,
        "report_sha": sha(report.read_bytes()),
        "reviewer": "review-fixture",
        "decision": "approved",
    }
    register_source(home, "lab", "prod", "rtsp://127.0.0.1/stream", False)
    scene["test"] = False
    scene["sources"][0]["ref"] = "prod"
    with pytest.raises(FileNotFoundError):
        compile_it(home, scene)
    with pytest.raises(ValueError, match="identity"):
        import_receipt(home, "other", canonical(doc), report)
    with pytest.raises(ValueError, match="hash"):
        import_receipt(home, "lab", canonical(doc | {"report_sha": "0" * 64}), report)
    import_receipt(home, "lab", canonical(doc), report)
    compile_it(home, scene)
    with pytest.raises(ValueError, match="already"):
        import_receipt(home, "lab", canonical(doc), report)
    (home / "approvals/lab/reports" / doc["report_sha"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="evidence changed"):
        compile_it(home, scene)


def test_revalidate_mutated_nested_binding(home, scene):
    edited = Graph.model_validate(scene)
    edited.bindings[0].period_ms = 60000
    with pytest.raises(ValidationError, match="gap shorter than sampling interval"):
        compile_graph(edited, home, "lab", 2)


def test_live_tracker_slot_budget(home, scene):
    scene["pipeline"] = {"live_slots": 1}
    with pytest.raises(ValueError, match="only supports RTSP"):
        compile_it(home, scene)
    scene["sources"][0]["ref"] = "cam2"
    assert json.loads(compile_it(home, scene)[0])["pipeline"]["live_slots"] == 1
    register_source(home, "lab", "three", "rtsp://example.invalid/3", True)
    scene["sources"].append({"id": "B", "ref": "three"})
    scene["bindings"].append(scene["bindings"][0] | {"source": "B", "id": "second"})
    with pytest.raises(ValueError, match="source count exceeds"):
        compile_it(home, scene)
    scene["pipeline"]["live_slots"] = 2
    compile_it(home, scene)
