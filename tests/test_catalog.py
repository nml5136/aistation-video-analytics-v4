"""Catalog and compiler-level acceptance. No device metrics are inferred from fixture artifacts."""

import asyncio
import json

import httpx
import pytest
from aistation.api import app_for
from aistation.assets import Change, Instance, ModelAsset, Ref, adapter
from aistation.auth import Principal, issue
from aistation.catalog import Catalog, Resolution
from aistation.compiler import compile_graph
from aistation.composition import instantiate
from aistation.controller import Controller
from aistation.journal import Scope
from aistation.presets import read_mapping
from aistation.schema import Graph
from conftest import ROOT, frame, item, manifest
from test_control import TestNode
from test_extensions import release


def definitions(name):
    return read_mapping(ROOT / "profiles/catalog" / (name + ".yaml"))


def register_model(home, name, family, labels, aliases=None):
    catalog = Catalog(home, "lab", True)
    data = manifest(home, name, family, labels)
    return release(
        catalog,
        ModelAsset(
            id=name,
            title=name,
            version="v1",
            variants={"default": data},
            capabilities={"object.person.detect": "1"},
            labels=aliases or {},
        ),
    )


def request_for(name):
    req = Instance.model_validate(definitions("instance"))
    req.providers["main"].id = name
    req.providers["main"].version = "v1"
    return req


def templates(home):
    c = Catalog(home, "lab", True)
    for name in ("dwell", "gate"):
        release(c, definitions(name))
    return c


def test_named_behavior_and_model_binding(home, replay):
    templates(home)
    register_model(home, "alpha", "yolox", ["person"])
    register_model(home, "beta", "dfine", ["worker"], {"worker": "person"})
    previous = None
    for name in ("alpha", "beta"):
        g = instantiate(Resolution(home, "lab", True), request_for(name))
        reloaded = Graph.model_validate_json(g.model_dump_json())
        assert g == reloaded
        assert compile_graph(g, home, "lab", 1) == compile_graph(reloaded, home, "lab", 1)
        plan = json.loads(compile_graph(g, home, "lab", 1)[0])
        if name == "beta":
            assert plan["nodes"] == previous["nodes"]
            assert plan["models"][0]["canonical_labels"] == ["person"]
            assert plan["models"][0]["engine"]["labels"] == ["worker"]
            assert plan["bindings"][0]["fingerprint"] != previous["bindings"][0]["fingerprint"]
        assert {a["kind"] for a in plan["assets"]} == {"model", "template", "behavior"}
        events, _ = replay(
            g.model_dump(),
            [frame(i * 200, item(model="main"), source="view", evaluated=["main"]) for i in range(5)],
        )
        assert len(events) == 1 and events[0]["frame"]["pts_ms"] == 400
        previous = plan


@pytest.mark.parametrize(
    "failure", ["slot", "missing", "type", "parameter", "tamper", "taxonomy", "timestamp"]
)
def test_template_rejects_invalid_dependencies(home, failure):
    templates(home)
    register_model(home, "alpha", "yolox", ["dog" if failure == "taxonomy" else "person"])
    req = request_for("alpha")
    if failure == "slot":
        req.providers["main"].contract = "2"
    if failure == "missing":
        req.providers.clear()
    if failure == "type":
        req.values["zone"] = [1, 2, 3]
    if failure == "parameter":
        req.values["duration"] = -1
    if failure == "timestamp":
        req.values["duration"] = True
    with pytest.raises(ValueError):
        g = instantiate(Resolution(home, "lab", True), req)
        if failure == "tamper":
            g.nodes[0].score = 0.9
        compile_graph(g, home, "lab", 1)


def test_catalog_immutable_retire_and_references(home, scene):
    catalog = Catalog(home, "lab", True)
    data = scene["models"][0]
    ref = Ref(id="scene", version="v1")
    asset = ModelAsset(
        id="scene",
        title="Scene",
        version="v1",
        variants={"default": data["artifact"]},
        capabilities={"person": "1"},
    )
    controller = Controller(home, TestNode())
    row = catalog.register(asset)
    with pytest.raises(ValueError, match="unreleased"):
        controller.apply("lab", Graph.model_validate(scene), 0)
    with pytest.raises(ValueError, match="immutable"):
        catalog.register(asset.model_copy(update={"title": "another"}))
    release(catalog, row)
    data["provider"] = {**ref.model_dump(), "capability": "person"}
    data.pop("artifact")
    controller.apply("lab", Graph.model_validate(scene), 0)
    cmd = Change(expected="RELEASED", target="DISABLED", digest=row["digest"], reason="accuracy")
    with pytest.raises(ValueError, match="running"):
        catalog.change("model", ref, cmd)
    controller.stop(Scope("lab", True, "gate"), 1)
    catalog.change("model", ref, cmd)
    with pytest.raises(ValueError, match="not released"):
        controller.apply("lab", Graph.model_validate(scene), 1)
    with pytest.raises(ValueError, match="stale"):
        catalog.change("model", ref, cmd)
    catalog.change("model", ref, cmd.model_copy(update={"expected": "DISABLED", "target": "RETIRED"}))
    details = catalog.details("model", ref)
    assert details["status"] == "RETIRED" and details["usage"][0]["graph"] == "gate"
    assert len(details["history"]) == 5
    assert Catalog(home, "lab", False).listing()["items"] == []


def test_adoption_keeps_existing_pins_and_prevents_raw_bypass(home, scene):
    node = TestNode()
    c = Controller(home, node)
    scene["sources"][0]["ref"] = "cam2"
    spec = Graph.model_validate(scene)
    c.apply("lab", spec, 0)
    catalog = Catalog(home, "lab", True)
    row = catalog.register(
        ModelAsset(
            id="scene",
            version="v1",
            title="adopt",
            variants={"default": spec.models[0].artifact},
            capabilities={"scene": "1"},
        )
    )
    node.owned.clear()
    c.reconcile_once()
    assert c.status(Scope("lab", True, "gate"))["node"]["revision"] == 1
    with pytest.raises(ValueError, match="unreleased"):
        compile_graph(spec, home, "lab", 2)
    release(catalog, row)
    with pytest.raises(ValueError, match="requires a provider"):
        compile_graph(spec, home, "lab", 2)
    scene["models"][0].pop("artifact")
    scene["models"][0]["provider"] = {"id": "scene", "version": "v1", "capability": "scene"}
    assert c.apply("lab", Graph.model_validate(scene), 1)["revision"] == 2


def test_shared_bank_requires_local_cross_namespace_import(home, scene):
    from aistation.compiler import register_source

    artifact = scene["models"][0]["artifact"]
    entry = ModelAsset(
        id="scene",
        version="v1",
        title="local",
        variants={"default": artifact},
        capabilities={"scene": "1"},
    )
    release(Catalog(home, "lab", True), entry)
    other = Catalog(home, "other", True)
    register_source(home, "other", "cam1", "rtsp://example.invalid/other", True)
    with pytest.raises(ValueError, match="namespace"):
        compile_graph(Graph.model_validate(scene), home, "other", 1)
    with pytest.raises(ValueError, match="local registration"):
        other.register(entry)
    assert not other.listing()["items"]
    release(other, other.register(entry, local=True))
    assert len(other.listing()["items"]) == 1


def test_production_asset_and_engine_approvals_remain_independent(home, scene):
    # All approvals below are isolated unit fixtures. No media service is started.
    from aistation.common import canonical, hash_file
    from aistation.compiler import register_source
    from aistation.release import import_receipt

    scene["test"] = False
    register_source(home, "lab", "live", "rtsp://example.invalid/probe", False)
    scene["sources"][0]["ref"] = "live"
    cat = Catalog(home, "lab", False)
    engine = scene["models"][0].pop("artifact")
    entry = ModelAsset(
        id="scene",
        version="v1",
        title="local",
        variants={"default": engine},
        capabilities={"scene": "1"},
    )
    scene["models"][0]["provider"] = {"id": "scene", "version": "v1", "capability": "scene"}
    row = cat.register(entry)
    ref = Ref(id="scene", version="v1")
    cat.change(
        "model",
        ref,
        Change(digest=row["digest"], expected="DRAFT", target="VALIDATED", reason="fixture"),
    )
    cmd = Change(digest=row["digest"], expected="VALIDATED", target="RELEASED", reason="test")
    doc = home / "test-report.txt"
    doc.write_bytes(b"fixture only")
    for kind, digest in [("assets", row["digest"]), ("models", engine)]:
        with pytest.raises(FileNotFoundError):
            cat.change("model", ref, cmd)
        data = {
            "tenant": "lab",
            "kind": kind,
            "digest": digest,
            "report_sha": hash_file(doc),
            "reviewer": "fixture",
            "decision": "approved",
        }
        import_receipt(home, "lab", canonical(data), doc)
    assert cat.change("model", ref, cmd)["status"] == "RELEASED"
    graph = Graph.model_validate(scene)
    assert compile_graph(graph, home, "lab", 1)
    (home / "approvals/lab/reports" / hash_file(doc)).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="evidence changed"):
        compile_graph(graph, home, "lab", 1)


def test_named_ports_cannot_claim_different_type(home):
    c = Catalog(home, "lab", True)
    broken = definitions("dwell")
    broken["inputs"]["subjects"] = "scene"
    with pytest.raises(ValueError, match="port type"):
        release(c, broken)
    assert not c.listing()["items"]


def test_dependency_guards_and_reactivation(home):
    cat = Catalog(home, "lab", True)
    with pytest.raises(FileNotFoundError):
        release(cat, definitions("gate"))
    child = release(cat, definitions("dwell"))
    parent = release(cat, definitions("gate"))
    assert cat.details("template", parent)["dependencies"][0]["id"] == child.id

    def change(kind, ref, to):
        row = cat.get(kind, ref)
        cat.change(
            kind, ref, Change(expected=row["status"], target=to, digest=row["digest"], reason="test")
        )

    with pytest.raises(ValueError, match="released catalog"):
        change("behavior", child, "DISABLED")
    change("template", parent, "DISABLED")
    change("behavior", child, "DISABLED")
    with pytest.raises(ValueError, match="not released"):
        change("template", parent, "RELEASED")
    change("behavior", child, "RELEASED")
    change("template", parent, "RELEASED")
    assert len(cat.details("behavior", child)["usage"]) == 1


@pytest.mark.parametrize("shape", ["deep", "diamond"])
def test_evidence_expansion_guard(home, scene, shape):
    deps = ["people", "area"]
    for i in range(32):
        key = "join" + str(i)
        next_op = (
            {"op": "hold", "hold_ms": 0, "deps": deps[-1:]}
            if shape == "deep"
            else {"op": "any", "deps": deps[-2:]}
        )
        scene["nodes"].append({"id": key, **next_op})
        deps.append(key)
    scene["bindings"][0]["root"] = deps[-1]
    with pytest.raises(ValueError, match="evidence budget"):
        compile_graph(Graph.model_validate(scene), home, "lab", 1)


def test_api_asset_lifecycle_and_schema_discovery(home):
    owner = Controller(home, TestNode())
    app = app_for(home, owner, False)

    def headers(role):
        key = issue(home, role, Principal(tenant="lab", test=True, role=role))
        return {"Authorization": "Bearer " + key.read_text().strip()}

    admin, read = headers("admin"), headers("read")

    async def check():
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client,
        ):
            path = "/v4/catalog"
            assert (await client.get(path)).status_code == 401
            body = definitions("dwell")
            assert (await client.post(path, headers=read, json=body)).status_code == 403
            row = (await client.post(path, headers=admin, json=body)).raise_for_status().json()
            route = path + "/behavior/person.dwell/1.0.0"
            for target in ("VALIDATED", "RELEASED"):
                payload = {
                    "expected": row["status"],
                    "target": target,
                    "reason": "fixture",
                    "digest": row["digest"],
                }
                row = (
                    (await client.post(route + "/transition", headers=admin, json=payload))
                    .raise_for_status()
                    .json()
                )
            assert (
                await client.post(route + "/transition", headers=admin, json=payload)
            ).status_code == 422
            page = (await client.get("/v4/discovery", headers=read)).raise_for_status().json()
            assert page["items"][0]["definition"]["parameters"]["threshold"]["unit"] == "ms"
            assert page["items"][0]["definition"]["inputs"] == {"subjects": "track"}
            assert "FleetInstance" in page["instance_schema"]["$defs"]
            assert "gate" in page["operators"] and "extension" in page["operators"]
            assert set(page["operators"]) == set(page["operator_metadata"])
            assert page["operator_metadata"]["gate"]["first_input"] == ["track", "cluster"]
            assert page["operator_metadata"]["compare"]["inputs"] == ["reading"]
            assert page["operator_metadata"]["behavior"]["named_inputs"]
            assert "object" in next(f["placements"] for f in page["families"] if f["id"] == "ctc")
            assert len((await client.get(route, headers=read)).json()["history"]) == 3
            bad = definitions("dwell")
            bad["nodes"][0]["deps"] = ["linger"]
            with pytest.raises(ValueError):
                Catalog(home, "lab", True).register(adapter.validate_python(bad))

    asyncio.run(check())
