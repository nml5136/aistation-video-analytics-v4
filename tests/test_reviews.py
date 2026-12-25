import json

import httpx
import pytest
from aistation.journal import Scope, database
from aistation.reviewer import Config, Reviewer
from PIL import Image
from test_control import add_event


def setup_job(home):
    key = Scope("lab", True, "gate")
    root = home / "evidence" / key.prefix
    root.mkdir(parents=True)
    for name, color in (("before.jpg", "white"), ("event.jpg", "black")):
        Image.new("RGB", (30, 20), color).save(root / name)
    add_event(home, key, "ev", str((root / "event.jpg").relative_to(home)), True)
    with database(home / "events.db", write=True) as db:
        db.execute(
            "INSERT INTO review_frames VALUES(?,?,?)",
            ("ev", 750, str((root / "before.jpg").relative_to(home))),
        )
    return key


def reviewer(home, handler, **opts):
    cfg = Config(
        tenant="lab",
        test=True,
        model="fixture",
        endpoint="http://127.0.0.1:1/v1/chat/completions",
        **opts,
    )
    return Reviewer(home, cfg, "hidden", httpx.Client(transport=httpx.MockTransport(handler)))


def test_structured_only(home):
    scope = setup_job(home)

    def ok(req):
        body = json.loads(req.content)
        content = body["messages"][1]["content"]
        assert req.headers["idempotency-key"] == "ev-job"
        assert len([x for x in content if x["type"] == "image_url"]) == 2
        assert content[1]["text"] == "relative_ms=-250"
        assert body["response_format"]["json_schema"]["strict"]
        assert not any(word in str(content) for word in ("rtsp://", "password", "hidden"))
        result = {
            "verdict": "REJECTED",
            "confidence": 0.83,
            "observation": "图像证据不足",
            "uncertainty": "测试",
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result)}}]})

    worker = reviewer(home, ok)
    assert worker.tick()
    assert not worker.tick()
    saved = worker.journal.reviews(scope, "ev")[0]
    assert saved["status"] == "DONE" and saved["result"]["verdict"] == "REJECTED"
    assert worker.journal.get(scope, "ev")["transition"] == "OPEN"


@pytest.mark.parametrize("failure", ["timeout", "format", "extra", "service"])
def test_fail_open_retry(home, failure):
    key = setup_job(home)

    def fail(req):
        if failure == "timeout":
            raise httpx.ReadTimeout("never persist secrets")
        if failure == "service":
            return httpx.Response(500, text="secret details")
        msg = (
            "oops"
            if failure == "format"
            else '{"verdict":"REJECTED","confidence":1,"observation":"x","uncertainty":"","command":"forbidden"}'
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": msg}}]})

    worker = reviewer(home, fail, max_attempts=2)
    assert worker.tick()
    assert worker.journal.reviews(key, "ev")[0]["status"] == "RETRY"
    with database(worker.journal.path, write=True) as db:
        db.execute("UPDATE review_jobs SET due_ms=0")
    assert worker.tick()
    row = worker.journal.reviews(key, "ev")[0]
    assert row["status"] == "UNAVAILABLE" and row["attempts"] == 2 and "secret" not in row["error"]
    assert worker.journal.get(key, "ev")["transition"] == "OPEN"


def test_competing_worker_no_duplicate(home):
    key = setup_job(home)
    a = reviewer(home, lambda _: None)
    b = reviewer(home, lambda _: None)
    assert a.claim()["id"] == "ev-job" and b.claim() is None
    with database(a.journal.path, write=True) as db:
        db.execute("UPDATE review_jobs SET due_ms=0")
    assert b.claim()["attempts"] == 1
    assert len(b.journal.reviews(key, "ev")) == 1


def test_no_remote_plain_http():
    with pytest.raises(ValueError):
        Config(tenant="lab", test=False, endpoint="http://example.org", model="test")
