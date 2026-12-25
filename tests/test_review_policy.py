"""Asynchronous, advisory-only review policy checks (A11, A14)."""

import json

import httpx
import pytest
from aistation.catalog import Catalog
from aistation.catalog_api import provenance
from aistation.controller import Controller
from aistation.journal import Scope, database
from aistation.reviewer import Config, Reviewer
from aistation.schema import Graph
from conftest import frame, item
from test_catalog import definitions
from test_extensions import release
from test_hardware import daemon as daemon  # noqa: PLC0414
from test_hardware import until

from tools.panel_fixture import create, graph


def policy(home, **updates):
    cat = Catalog(home, "lab", True)
    for name in ["prompt", "vlm"]:
        release(cat, definitions(name))
    return release(cat, definitions("policy") | updates).model_dump()


@pytest.mark.parametrize(
    "settings,expected",
    [
        ({"triggers": ["always"]}, True),
        ({"triggers": ["manual"]}, False),
        ({"triggers": ["sample"], "sample_rate": 1.0}, True),
        ({"triggers": ["confidence"], "min_score": 0.5, "max_score": 0.9}, True),
        ({"triggers": ["confidence"], "min_score": 0.2, "max_score": 0.4}, False),
        ({"triggers": ["change"]}, False),
    ],
)
def test_policy_routes_by_facts(home, scene, replay, settings, expected):
    scene["bindings"][0].update(review_policy=policy(home, **settings), hold_ms=0, hits=1)
    events, _ = replay(scene, [frame(0, item(score=0.75))])
    assert len(events) == 1 and events[0]["review"] is expected
    assert events[0]["body"]["review_policy"]["vlm"]["version"] == "1.0.0"
    assert "instruction" not in events[0]["body"]["review_policy"]


def test_explicit_conflict_three_states(home, scene, replay):
    scene["nodes"] += [
        {"id": "one", "op": "count", "at_least": 1, "deps": ["area"]},
        {"id": "two", "op": "count", "at_least": 2, "deps": ["area"]},
        {"id": "disagree", "op": "conflict", "deps": ["one", "two"]},
    ]
    scene["bindings"][0].update(
        root="disagree", review_policy=policy(home, triggers=["conflict"]), hold_ms=0, hits=1
    )
    events, _ = replay(scene, [frame(0, item(), evaluated=[]), frame(200, item())])
    assert len(events) == 1 and events[0]["frame"]["pts_ms"] == 200 and events[0]["review"]


@pytest.mark.gpu
def test_event_survives_reviewer_outage_five_frame_context_and_pins(daemon, proof):
    home, _ = daemon
    c = Controller(home)
    create(home)
    g = graph()
    g["bindings"][0]["review_policy"] = policy(home, max_per_minute=1)
    spec = Graph.model_validate(g)
    scope = Scope("lab", True, "panel")
    c.apply("lab", spec, 0)
    until(lambda: c.status(scope)["node"]["state"] == "EOS")
    # No reviewer exists until after the event and evidence have been persisted.
    events = c.journal.events(scope)["items"]
    event = next(e for e in events if e["kind"] == "limit" and e["transition"] == "OPEN")
    raw = c.journal.get(scope, event["id"])["payload"]
    assert c.journal.evidence(scope, event["id"]).stat().st_size > 0
    assert c.journal.reviews(scope, event["id"])[0]["status"] == "READY"
    with database(home / "events.db") as db:
        times = [
            r[0]
            for r in db.execute(
                "SELECT pts_ms FROM review_frames WHERE event_id=? ORDER BY pts_ms", (event["id"],)
            )
        ]
    assert times == [1000, 1500, 2500, 3000]
    cfg = Config(
        tenant="lab",
        test=True,
        provider="local-vision",
        model="station-vision-production",
        model_version="1.0.0",
        accept_unversioned=False,
        endpoint="http://127.0.0.1:1/v1/chat/completions",
    )
    calls = []

    def transport(request):
        payload = json.loads(request.content)
        assert definitions("prompt")["instruction"] in payload["messages"][0]["content"]
        assert payload["model"] == cfg.model
        assert len([v for v in payload["messages"][1]["content"] if v["type"] == "image_url"]) == 5
        calls.append(request.headers["idempotency-key"])
        result = {
            "verdict": "REJECTED",
            "confidence": 0.72,
            "observation": "仅限协议测试",
            "uncertainty": "合成仪表",
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    with httpx.Client(transport=httpx.MockTransport(transport)) as client:
        assert (
            Reviewer(home, cfg.model_copy(update={"model_version": "2.0.0"}), client=client).claim()
            is None
        )
        worker = Reviewer(home, cfg, client=client)
        assert worker.tick()
        saved = c.journal.reviews(scope, event["id"])[0]
        assert saved["result"]["relative_ms"] == [-1000, -500, 0, 500, 1000]
        assert saved["result"]["advisory"] and len(calls) == 1
        assert c.journal.get(scope, event["id"])["payload"] == raw
        assert c.journal.request_review(scope, event["id"], "event")["job"] == saved["id"]
        another = c.journal.request_review(scope, event["id"], "manual")
        assert worker.claim() == {"deferred": True}
        assert c.journal.reviews(scope, event["id"])[-1]["id"] == another["job"]
    data = provenance(c, scope, event["id"])
    assert set(data["points"]) == {"PI-101"}
    assert {r["kind"] for r in data["release_assets"]} == {"prompt", "review", "vlm"}
    assert data["revision"] == 1 and data["binding"]["id"] == "pressure"
    assert (
        next(r["result"] for r in data["reviews"] if r["result"])["versions"]["review"]["id"]
        == "meter.exception"
    )
    proof(
        relative_ms=saved["result"]["relative_ms"],
        verdict=saved["result"]["verdict"],
        original_unchanged=True,
        reviewer="httpx.MockTransport",
        queued_while_offline=True,
    )
    c.close()
