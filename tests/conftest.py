from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get("AIS_BUILD", ROOT / "build")).resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "control"), str(BUILD / "py")]

from aistation.common import canonical, sha
from aistation.compiler import register_source
from aistation.models import FORMAT, Engine


@pytest.fixture(autouse=True)
def categories(request):
    flags = sorted({m.name for m in request.node.iter_markers()} & {"gpu", "live", "model"})
    request.node.user_properties.append(("categories", json.dumps(flags or ["portable"])))


@pytest.fixture
def proof(request):
    """Attach non-sensitive measurements to local JUnit exports only."""

    def submit(**values):
        request.node.user_properties.append(("proof", json.dumps(values, allow_nan=False)))

    return submit


@pytest.fixture
def home(tmp_path):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"source entry for compiler only")
    register_source(tmp_path, "lab", "cam1", media.as_uri(), True)
    register_source(tmp_path, "lab", "cam2", "rtsp://example.invalid/2", True)
    return tmp_path


def manifest(home, name, family, labels, *, threshold=0.25):
    data = (name + "-contract-only").encode()
    pre, decoder = FORMAT[family]
    spec = Engine(
        id=name,
        version="v1",
        family=family,
        source_sha=sha(b"fixture"),
        labels=labels,
        license_ref="unit test",
        threshold=threshold,
        nms=0.5,
        abi="ais-engine/1",
        engine_sha=sha(data),
        network_sha=sha(b"network"),
        input="images",
        outputs=["x", "y"] if family == "simcc" else ["ais_detections"],
        width=640,
        height=640,
        batch=4,
        precision="fp16",
        preprocess=pre,
        decoder=decoder,
        trt="10.16.0",
        gpu="TEST",
        sm=86,
        parity={},
    )
    body = canonical(spec.model_dump())
    digest = sha(body)
    folder = home / "artifacts" / digest
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_bytes(body)
    (folder / "model.engine").write_bytes(data)
    return digest


@pytest.fixture
def scene(home):
    digest = manifest(home, "scene", "yolox", ["person", "truck", "car"])
    return {
        "graph": "gate",
        "test": True,
        "sources": [{"id": "A", "ref": "cam1"}],
        "models": [{"id": "base", "mode": "primary", "artifact": digest}],
        "nodes": [
            {"id": "people", "op": "objects", "model": "base", "labels": ["person"]},
            {
                "id": "area",
                "op": "inside",
                "deps": ["people"],
                "zone": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
            },
        ],
        "bindings": [
            {
                "id": "intrusion",
                "source": "A",
                "root": "area",
                "code": "V01",
                "period_ms": 200,
                "hits": 5,
                "hold_ms": 800,
                "max_gap_ms": 300,
                "recover_ms": 2000,
            }
        ],
    }


@pytest.fixture
def replay(home):
    import subprocess

    from aistation.compiler import compile_graph
    from aistation.schema import Graph

    def run(spec, frames):
        exe = BUILD / "ais-replay"
        if not exe.is_file():
            pytest.fail("build ais-replay before running tests")
        data, _ = compile_graph(Graph.model_validate(spec), home, "lab", 1)
        plan = home / "plan.json"
        plan.write_bytes(data)
        file = home / "observations.jsonl"
        file.write_text("".join(json.dumps(f) + "\n" for f in frames))
        result = subprocess.run(
            [exe, plan, file], text=True, check=False, capture_output=True, timeout=10
        )
        assert not result.returncode, result.stderr
        return [json.loads(s) for s in result.stdout.splitlines()], json.loads(result.stderr)

    return run


def item(x=0.5, y=0.8, *, track="t1", label="person", model="base", w=0.18, h=0.5, score=0.93, **kwargs):
    return dict(
        model=model, track=track, label=label, box=[x - w / 2, y - h, w, h], score=score, **kwargs
    )


def frame(t, *objects, evaluated=("base",), faults=(), **kw):
    return {
        "source": "A",
        "session": "one",
        "seq": t + 1,
        "pts_ms": t,
        "evaluated": evaluated,
        "faults": faults,
        "objects": list(objects),
    } | kw
