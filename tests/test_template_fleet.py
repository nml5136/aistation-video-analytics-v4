"""Deployment grouping of versioned camera instances keeps their provenance and slot contracts."""

import json

import pytest
from aistation.assets import FleetInstance, Provider, instance_adapter
from aistation.catalog import Resolution
from aistation.compiler import compile_graph, graph_digests, register_source
from aistation.composition import instantiate
from aistation.presets import fleet
from aistation.rollout import substitute
from aistation.schema import Graph
from test_catalog import definitions, register_model, templates


def pair(home):
    templates(home)
    register_model(home, "first", "yolox", ["person"])
    register_model(home, "second", "dfine", ["worker"], {"worker": "person"})
    request = instance_adapter.validate_python(definitions("yard"))
    assert isinstance(request, FleetInstance)
    register_source(home, "lab", "cam3", "rtsp://example.invalid/3", True)
    for i, x in enumerate(request.cameras.values()):
        x.values["camera"] = "cam" + str(i + 2)
        x.providers["main"].id = "first"
        x.providers["main"].version = "v1"
    return request


def test_fleet_template_pins_and_slot_replacement(home):
    request = pair(home)
    request.live_slots = 4
    a = instantiate(Resolution(home, "lab", True), request)
    assert a == Graph.model_validate_json(a.model_dump_json())
    initial = json.loads(compile_graph(a, home, "lab", 1)[0])
    assert initial["assets"] == graph_digests(a, home, "lab")["assets"]
    assert {k["kind"] for k in initial["assets"]} == {"template", "model", "behavior"}
    assert len(initial["models"]) == 1
    assert [b["id"] for b in initial["bindings"]] == ["east.loiter", "west.loiter"]
    assert {n["args"]["hold_ms"] for n in initial["nodes"] if n["op"] == "hold"} == {400, 800}
    candidate = Provider(id="second", version="v1", capability="object.person.detect")
    b = substitute(home, "lab", a, "main", candidate)
    after = json.loads(compile_graph(b, home, "lab", 2)[0])
    assert a.nodes == b.nodes and a.bindings == b.bindings
    assert all(x.providers["main"] == candidate for x in b.instance.cameras.values())
    assert a.models[0].provider.id == "first" and after["models"][0]["engine"]["id"] == "second"
    assert initial["models"][0]["artifact"] != after["models"][0]["artifact"]
    assert b.pipeline.live_slots == 4
    b.bindings[0].period_ms = 150
    with pytest.raises(ValueError, match="edited outside"):
        graph_digests(b, home, "lab")
    with pytest.raises(ValueError, match="edited outside"):
        compile_graph(b, home, "lab", 2)


def test_fleet_template_rejects_mixed_and_conflicting_members(home):
    req = pair(home)
    items = {k: instantiate(Resolution(home, "lab", True), v) for k, v in req.cameras.items()}
    items["west"].instance = None
    with pytest.raises(ValueError, match="all single template"):
        fleet("mixed", items)
    req.cameras["east"].providers["main"].id = "second"
    with pytest.raises(ValueError, match="placement conflict"):
        instantiate(Resolution(home, "lab", True), req)


def test_fleet_api_publish_query_and_restore(home):
    import asyncio

    import httpx
    from aistation.api import app_for
    from aistation.auth import Principal, issue
    from aistation.controller import Controller
    from test_control import TestNode

    request = pair(home)
    key = issue(home, "operator", Principal(tenant="lab", test=True, role="admin"))
    app = app_for(home, Controller(home, TestNode()), False)

    async def exercise():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://local",
                headers={"Authorization": "Bearer " + key.read_text().strip()},
            ) as client,
        ):
            for expected, duration in enumerate([400, 950]):
                request.cameras["east"].values["duration"] = duration
                graph = (
                    (await client.post("/v4/instances", json=request.model_dump()))
                    .raise_for_status()
                    .json()
                )
                payload = {"expected": expected, "graph": graph}
                preview = (await client.post("/v4/validate", json=payload)).raise_for_status().json()
                new = (await client.post("/v4/graphs", json=payload)).raise_for_status().json()
                assert preview["revision"] == new["revision"] == expected + 1
                assert (await client.get(f"/v4/graphs/yard/versions/{expected + 1}")).json() == graph
            restore = await client.post("/v4/graphs/yard/rollback", json={"expected": 2, "revision": 1})
            assert restore.raise_for_status().json()["revision"] == 3
            saved = (await client.get("/v4/graphs/yard/versions/3")).raise_for_status().json()
            assert saved["instance"]["cameras"]["east"]["values"]["duration"] == 400
            assert saved["instance"]["cameras"]["west"]["values"]["duration"] == 800

    asyncio.run(exercise())


@pytest.mark.gpu
def test_registered_camera_instances_batched(tmp_path, proof):
    from test_hardware import run, source
    from test_rollout import real_asset

    source(tmp_path, "sample_qHD.mp4", "cam1")
    source(tmp_path, "sample_1080p_h265.mp4", "cam2")
    real_asset(tmp_path, "yolox-s")
    templates(tmp_path)
    req = instance_adapter.validate_python(definitions("yard"))
    graph = instantiate(Resolution(tmp_path, "lab", True), req)
    assert len(graph.models) == 1 and graph.models[0].id == "main"
    metrics = run(tmp_path, graph.model_dump())
    a = metrics["analysis"]
    assert set(a["frames_by_source"]) == {"east", "west"}
    assert a["frames"] == sum(a["frames_by_source"].values()) == a["nvinfer_images"]["main"]
    assert a["batch_histogram"]["2"] > 0 and a["rules"]["evaluated"] == a["frames"]
    assert all(x["nvdec"] and not x["dropped_overload"] for x in metrics["sources"].values())
    proof(
        frames=a["frames_by_source"],
        batches=a["batch_histogram"],
        images=a["nvinfer_images"],
        independent_templates=2,
        shared_placements=len(graph.models),
    )
