"""Trusted offline import and family-independent GPU detector interface."""

import json

import pytest
from aistation.assets import Ref
from aistation.builder import BuildSpec, import_model
from aistation.catalog import Catalog
from aistation.common import hash_file
from aistation.journal import Journal, Scope
from test_extensions import release
from test_hardware import run, source


def export(path, *, score=0.6, label=0, duplicate=False):
    import numpy as np
    import onnx
    from onnx import TensorProto as t
    from onnx import helper as h
    from onnx import numpy_helper as nh

    # A contract fixture with a real image-dependent score, not a trained detector.
    weights = np.zeros((3, 12), np.float32)
    weights[:, 4] = 0.1
    layers = [
        h.make_node("GlobalAveragePool", ["images"], ["pooled"]),
        h.make_node("Flatten", ["pooled"], ["vectors"], axis=1),
        h.make_node("MatMul", ["vectors", "weights"], ["raw"]),
        h.make_node("Add", ["raw", "bias"], ["flat"]),
        h.make_node("Reshape", ["flat", "shape"], ["output"]),
    ]
    extra = [51, 20, 63, 48, 0.8, 0] if duplicate else [0] * 6
    graph = h.make_graph(
        layers,
        "station-test",
        [h.make_tensor_value_info("images", t.FLOAT, ["batch", 3, 64, 64])],
        [h.make_tensor_value_info("output", t.FLOAT, ["batch", 2, 6])],
        [
            nh.from_array(weights, "weights"),
            nh.from_array(np.array([6, 8, 50, 60, score, label, *extra], np.float32), "bias"),
            nh.from_array(np.array([0, 2, 6], np.int64), "shape"),
        ],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return BuildSpec(
        recipe={
            "id": "contract-test",
            "version": "v1",
            "family": "xyxy",
            "labels": ["test-target"],
            "source_sha": hash_file(path),
            "license_ref": "test fixture",
        },
        title="Generic detector contract",
        capabilities={"test.detect": "1"},
        variants={
            "default": {"batch": 2, "optimization": 0, "workspace": 128},
            "full": {"precision": "fp32", "batch": 1, "optimization": 0, "workspace": 128},
        },
    )


@pytest.mark.model
@pytest.mark.parametrize("reason", ["score", "label", "sha"])
def test_invalid_detector_not_registered(tmp_path, reason):
    path = tmp_path / "test.onnx"
    spec = export(path, score=1.1 if reason == "score" else 0.6, label=1 if reason == "label" else 0)
    if reason == "sha":
        path.write_bytes(b"corrupted")
    c = Catalog(tmp_path, "lab", True)
    with pytest.raises(
        ValueError, match={"score": "probability", "label": "class index", "sha": "SHA"}[reason]
    ):
        import_model(c, spec, path)
    assert not c.listing()["items"]


@pytest.mark.model
@pytest.mark.gpu
def test_generic_export_variants_archive_and_deepstream(tmp_path):
    file = tmp_path / "test.onnx"
    spec = export(file)
    c = Catalog(tmp_path, "lab", True)
    row = import_model(c, spec, file)
    assert row["status"] == "DRAFT"
    assert import_model(c, spec, file) == row
    ref = release(c, row)
    detail = c.details("model", ref)
    assert {e["batch"] for e in detail["engines"].values()} == {1, 2}
    assert {e["precision"] for e in detail["engines"].values()} == {"fp16", "fp32"}
    source(tmp_path, "sample_qHD.mp4", "road")
    graph = {
        "graph": "probe",
        "sources": [{"id": "A", "ref": "road"}],
        "pipeline": {"tracker": "iou", "trace": True},
        "models": [
            {
                "id": "base",
                "mode": "primary",
                "provider": {**ref.model_dump(), "capability": "test.detect"},
            }
        ],
        "nodes": [{"id": "candidate", "op": "objects", "model": "base", "labels": ["test-target"]}],
        "bindings": [
            {
                "id": "presence",
                "source": "A",
                "root": "candidate",
                "code": "TEST",
                "period_ms": 500,
                "evidence": False,
            }
        ],
    }
    m = run(tmp_path, graph)
    assert m["sources"]["A"]["nvdec"] and m["analysis"]["nvinfer_images"]["base"] > 50
    assert Journal(tmp_path).events(Scope("lab", True, "probe"))["items"]
    plan = json.loads((tmp_path / "run.json").read_bytes())
    assert plan["models"][0]["engine"]["decoder"] == "xyxy6"
    assert plan["models"][0]["artifact"] == row["definition"]["variants"]["default"]
    assert not Catalog(tmp_path, "lab", False).listing()["items"]
    wrong = spec.model_copy(update={"title": "changed"})
    with pytest.raises(ValueError, match="immutable"):
        import_model(c, wrong, file)
    saved = tmp_path / "model-store" / "lab" / "test" / "weights" / (spec.recipe.source_sha + ".onnx")
    assert hash_file(file) == hash_file(saved)
    saved.chmod(0o600)
    saved.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="archive drift"):
        import_model(c, spec, file)
    assert c.get("model", Ref(id="contract-test", version="v1"))["status"] == "RELEASED"
