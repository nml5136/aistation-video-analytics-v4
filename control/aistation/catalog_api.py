"""Authenticated discovery, release and historical lineage, independent of a UI."""

from __future__ import annotations

import json
import re

from fastapi import Depends, Query

from . import __version__
from .assets import Asset, Change, InstanceSpec, Ref, adapter, instance_adapter
from .auth import Principal
from .catalog import Catalog, Resolution
from .common import canonical, check, sha
from .composition import OPERATORS, instantiate
from .correlation import results
from .journal import Scope
from .models import FORMAT
from .ports import operator_metadata, placements
from .schema import Graph


def discovery(cat: Catalog, after=0, limit=100):
    ops = OPERATORS.json_schema()
    page = cat.listing(status="RELEASED", after=after, limit=limit)
    return {
        "runtime": __version__,
        "extension_abi": "ais-extension/1",
        "families": [
            {"id": k, "preprocess": p, "decoder": d, "placements": placements(k)}
            for k, (p, d) in sorted(FORMAT.items())
        ],
        "operator_metadata": operator_metadata(ops["discriminator"]["mapping"]),
        "operators": ops["discriminator"]["mapping"],
        "operator_schema": ops,
        "graph_schema": Graph.model_json_schema(),
        "asset_schema": adapter.json_schema(),
        "instance_schema": instance_adapter.json_schema(),
        "items": page["items"],
        "next": page["next"],
    }


def provenance(owner, scope, event_id):
    check(re.fullmatch(r"[a-f0-9]{64}", event_id), "invalid event ID")
    event = owner.journal.get(scope, event_id)
    if event is None:
        raise FileNotFoundError("event not found")
    row = owner.version(scope, event["revision"])
    check(sha(row["plan"]) == row["digest"], "plan content drift")
    plan = json.loads(row["plan"])
    binding = next((b for b in plan["bindings"] if b["id"] == event["binding"]), None)
    check(
        binding and binding["fingerprint"] == json.loads(event["payload"])["body"]["binding_sha"],
        "event and configuration differ",
    )
    needed = {binding["root"]}
    for n in reversed(plan["nodes"]):
        if n["id"] in needed:
            needed.update(n["deps"])
    steps = [n for n in plan["nodes"] if n["id"] in needed]
    points = {n["args"]["point"] for n in steps if "point" in n["args"]}
    models = {n["args"][k] for n in steps for k in ("model", "pose") if n["args"].get(k)}
    for key in points:
        c = plan["points"][key]
        models.update(filter(None, [c.get("locator"), (c.get("digital") or {}).get("ocr")]))
    for m in reversed(plan["models"]):
        via = (m.get("selector") or {}).get("via")
        if m["id"] in models and via:
            models.add(via)
    if any(m["id"] in models and m["mode"] in ("object", "person") for m in plan["models"]):
        models.add(plan["models"][0]["id"])
    return {
        "event_id": event_id,
        "graph": scope.graph,
        "revision": event["revision"],
        "digest": row["digest"],
        "runtime": plan.get("runtime", "4.0.0"),
        "binding": binding,
        "steps": steps,
        "models": [
            {
                "placement": m["id"],
                "artifact": m["artifact"],
                "provider": m.get("provider"),
                "canonical_labels": m.get("canonical_labels"),
                "engine": {
                    k: m["engine"][k]
                    for k in (
                        "id",
                        "family",
                        "version",
                        "engine_sha",
                        "source_sha",
                        "precision",
                        "gpu",
                        "trt",
                    )
                },
            }
            for m in plan["models"]
            if m["id"] in models
        ],
        "points": {
            k: {
                "version": plan["points"][k]["version"],
                "digest": sha(
                    canonical({i: j for i, j in plan["points"][k].items() if i != "implementation"})
                ),
            }
            for k in sorted(points)
        },
        "release_assets": plan.get("assets", []),
        "reviews": owner.journal.reviews(scope, event_id),
    }


def register_catalog_api(app, home, owner, access, admin):
    def catalog(p):
        return Catalog(home, p.tenant, p.test, create=False)

    @app.get("/v4/correlations")
    def correlations(
        after: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=500),
        p: Principal = Depends(access),
    ):
        return results(home, p.tenant, p.test, after, limit)

    @app.get("/v4/catalog")
    def listing(
        kind: str | None = None,
        status: str | None = None,
        after: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=500),
        p: Principal = Depends(access),
    ):
        return catalog(p).listing(kind, status, after, limit)

    @app.get("/v4/discovery")
    def descriptors(
        after: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=500),
        p: Principal = Depends(access),
    ):
        return discovery(catalog(p), after, limit)

    @app.post("/v4/catalog")
    def register(payload: Asset, p: Principal = Depends(admin)):
        with owner().lock:
            return catalog(p).register(payload)

    @app.get("/v4/catalog/{kind}/{name}/{version}")
    def detail(kind: str, name: str, version: str, p: Principal = Depends(access)):
        return catalog(p).details(kind, Ref(id=name, version=version))

    @app.post("/v4/catalog/{kind}/{name}/{version}/transition")
    def transition(kind: str, name: str, version: str, payload: Change, p: Principal = Depends(admin)):
        with owner().lock:
            return catalog(p).change(kind, Ref(id=name, version=version), payload)

    @app.post("/v4/instances")
    def render(payload: InstanceSpec, p: Principal = Depends(admin)):
        return instantiate(Resolution(home, p.tenant, p.test), payload)

    @app.get("/v4/graphs/{name}/events/{event_id}/provenance")
    def lineage(name: str, event_id: str, p: Principal = Depends(access)):
        return provenance(owner(), Scope(p.tenant, p.test, name), event_id)
