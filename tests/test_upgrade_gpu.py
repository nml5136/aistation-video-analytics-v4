"""Offline hardware acceptance using SDK movies and local, pinned models."""

import json
import os
import sqlite3
from pathlib import Path

import pytest
from aistation.assets import Provider
from aistation.catalog import Catalog
from aistation.common import hash_file
from aistation.compiler import compile_graph
from aistation.models import Recipe
from aistation.rollout import substitute, warm
from aistation.schema import Graph
from conftest import ROOT
from test_extensions import release
from test_hardware import daemon as daemon  # noqa: PLC0414
from test_hardware import run, source
from test_rollout import real_asset


def street(home):
    source(home, "sample_qHD.mp4", "road")
    return {
        "graph": "road",
        "pipeline": {"tracker": "nvdcf", "trace": True},
        "sources": [{"id": "A", "ref": "road"}],
        "models": [
            {"id": "main", "mode": "primary", "provider": real_asset(home, "yolox-s").model_dump()}
        ],
        "nodes": [{"op": "objects", "id": "people", "model": "main", "labels": ["person"]}],
        "bindings": [
            {
                "id": "presence",
                "source": "A",
                "root": "people",
                "code": "people",
                "period_ms": 500,
                "evidence": False,
            }
        ],
    }


@pytest.mark.gpu
def test_four_scene_real_plan_and_evidence(daemon, proof):
    from tools.area_demo import execute

    home, _ = daemon
    result = execute(home)
    assert result["dropped"] == 0 and result["joint_alerts"] >= 1
    assert result["nvinfer_images"]["main"] == 50
    assert result["review_status"] == "READY" and result["steps"][-1] == "gate"
    proof(**result)


@pytest.mark.gpu
def test_real_shadow_isolated(tmp_path, proof):
    from tools.shadow import compare

    spec = Graph.model_validate(street(tmp_path))
    result = compare(tmp_path, "lab", spec, "main", real_asset(tmp_path, "dfine-n"))
    proof(**result)
    assert result["baseline"]["frames"]["A"] > 50
    assert result["baseline"]["inference"] == result["candidate"]["inference"]
    assert not result["production_approval"] and not (tmp_path / "events.db").exists()


@pytest.mark.gpu
def test_ten_business_bindings_share_inference(tmp_path, proof):
    spec = street(tmp_path)
    for i in range(9):
        spec["nodes"].append(
            {"id": "count" + str(i), "op": "count", "deps": ["people"], "at_least": i + 1}
        )
        spec["bindings"].append(
            {
                "id": "rule" + str(i),
                "source": "A",
                "root": "count" + str(i),
                "code": "count",
                "period_ms": 500,
                "evidence": False,
            }
        )
    metrics = run(tmp_path, spec)
    assert metrics["sources"]["A"]["nvdec"]
    a = metrics["analysis"]
    assert (
        a["frames"] == a["nvinfer_images"]["main"] > 50 and a["rules"]["evaluated"] == 10 * a["frames"]
    )
    assert a["planned_engine_calls"]["main"] == a["frames"]
    proof(
        bindings=len(spec["bindings"]),
        frames=a["frames"],
        evaluated=a["rules"]["evaluated"],
        nvinfer_images=a["nvinfer_images"],
        nvdec=metrics["sources"]["A"]["nvdec"],
    )


@pytest.mark.gpu
@pytest.mark.model
def test_ppe_package_second_version_no_business_change(tmp_path, proof):
    from aistation.builder import BuildSpec, import_model
    from aistation.presets import read_mapping

    from tools.shadow import compare

    spec = street(tmp_path)
    c = Catalog(tmp_path, "lab", True)
    cap = "ppe.head"
    name = "ppe-helmet-workwear-v1"
    spec["models"].append(
        {"id": "ppe", "mode": "frame", "provider": real_asset(tmp_path, name, cap).model_dump()}
    )
    spec["nodes"].append(
        {
            "op": "associate",
            "id": "bare",
            "model": "ppe",
            "positive": "helmet",
            "negative": "no_helmet",
            "part": "head",
            "deps": ["people"],
        }
    )
    spec["bindings"][0]["root"] = "bare"
    original = Graph.model_validate(spec)
    # Same ONNX, independent TensorRT build and a new version. No accuracy/training claim.
    build = BuildSpec.model_validate(read_mapping(ROOT / "profiles/catalog/ppe-build.yaml"))
    path = Path(json.loads(Path(os.environ["AIS_ONNX_INDEX"]).read_bytes())[name])
    release(c, import_model(c, build, path))
    receipt = Provider(id=name, version=build.recipe.version, capability=cap)
    shadow = compare(tmp_path, "lab", original, "ppe", receipt)
    assert shadow["candidate"]["models"]["ppe"] != shadow["baseline"]["models"]["ppe"]
    assert shadow["baseline"]["inference"] == shadow["candidate"]["inference"]
    assert shadow["baseline"]["models"]["main"] == shadow["candidate"]["models"]["main"]
    assert not shadow["production_approval"]
    g = substitute(tmp_path, "lab", original, "ppe", receipt)
    assert (
        g.nodes == original.nodes
        and g.bindings == original.bindings
        and g.models[0] == original.models[0]
    )
    assert warm(tmp_path, compile_graph(g, tmp_path, "lab", 1)[0], "ppe")["batches"] == [1, 2]
    stats = run(tmp_path, g.model_dump())["analysis"]
    assert stats["nvinfer_images"]["main"] == stats["nvinfer_images"]["ppe"] > 50
    proof(
        before=original.models[1].provider.version,
        after=g.models[1].provider.version,
        source_sha=build.recipe.source_sha,
        same_weights=True,
        shadow=shadow,
        warmup_batches=[1, 2],
    )


@pytest.mark.gpu
@pytest.mark.parametrize("pipeline", ["direct", "cascade", "ambiguous"])
def test_real_vehicle_ocr_and_subject_join(tmp_path, pipeline, proof):
    from aistation.pack import publish
    from test_ctc import network

    spec = street(tmp_path)
    path = tmp_path / "probe.onnx"
    network(path)
    # Checks dynamic GPU vehicle crop -> OCR -> same track. Probe has no plate vocabulary/training.
    recipe = Recipe(
        id="text-probe",
        family="ctc",
        version="1",
        source_sha=hash_file(path),
        threshold=0.3,
        labels=["<blank>", *list("0123456789-.")],
        license_ref="synthetic contract only",
    )
    d = publish(recipe, path, tmp_path, 4, "fp16", 0, 0, 128)["artifact"]
    spec["models"].append(
        {
            "id": "plate",
            "mode": "object",
            "artifact": d,
            "selector": {"labels": ["car", "truck"], "window": [0.15, 0.4, 0.7, 0.6]},
        }
    )
    if pipeline != "direct":
        from test_model_import import export

        locator = tmp_path / "plate.onnx"
        loc = export(locator, duplicate=pipeline == "ambiguous").recipe.model_copy(
            update={"id": "probe-locator", "labels": ["plate"]}
        )
        bundle = publish(loc, locator, tmp_path, 4, "fp16", 0, 0, 128)
        # Declare the dependent OCR first. No explicit locator rule is necessary.
        spec["models"][1]["selector"] = {"via": "locator", "labels": ["plate"], "min_score": 0.5}
        spec["models"].append(
            {
                "id": "locator",
                "mode": "object",
                "artifact": bundle["artifact"],
                "selector": {"labels": ["car", "truck"], "window": [0, 0.2, 1, 0.8]},
            }
        )
    spec["nodes"][0]["labels"] = ["car", "truck"]
    spec["nodes"].append({"id": "number", "op": "roi", "model": "plate", "deps": ["people"]})
    spec["bindings"][0]["root"] = "number"
    stats = run(tmp_path, spec)["analysis"]
    metrics = stats["specialists"]["plate"]
    proof(
        route=pipeline,
        models=stats["specialists"],
        frames=stats["frames"],
        trained_plate_recognition=False,
    )
    if pipeline == "ambiguous":
        assert metrics["ambiguous"] == stats["specialists"]["locator"]["crops"] > 20
        assert metrics["crops"] == 0
        return
    if pipeline == "cascade":
        assert stats["specialists"]["locator"]["crops"] >= metrics["crops"]
        assert [m["id"] for m in json.loads((tmp_path / "run.json").read_bytes())["models"]] == [
            "main",
            "locator",
            "plate",
        ]
    assert metrics["crops"] > 20 and metrics["batches"] < metrics["crops"]
    with sqlite3.connect(tmp_path / "events.db") as db:
        objects = [
            o
            for row in db.execute("SELECT facts FROM trace")
            for o in json.loads(row[0])["objects"]
            if "plate" in o.get("attributes", {})
        ]
    if pipeline == "cascade":
        for o in objects:
            assert o["attributes"]["plate"]["via"] == "locator"
            assert o["attributes"]["locator"]["detections"] == 1
            assert len(o["attributes"]["plate"]["crop_px"]) == 4
    assert len(objects) == metrics["crops"]
    assert all(
        o["label"] in ("car", "truck") and o["track"] and "text" in o["attributes"]["plate"]
        for o in objects
    )
