"""Use a fresh local namespace to exercise HTTP, gRPC, DeepStream, event delivery and evidence."""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from pathlib import Path

import httpx
from aistation.auth import Principal, issue
from aistation.common import atomic_file, canonical, check
from aistation.run import ROOT, launch

from tools.panel_fixture import create, graph
from tools.panel_report import render


def exercise(client: httpx.Client, out: Path):
    def request(path, body=None):
        res = client.get(path) if body is None else client.post(path, json=body)
        res.raise_for_status()
        return res.json()

    capabilities = request("/v4/capabilities")
    body = {"expected": 0, "graph": graph()}
    request("/v4/validate", body)
    status = request("/v4/graphs", body)
    graph_url = "/v4/graphs/panel"
    until = time.monotonic() + 25
    while status["state"] in ("RUNNING", "STARTING"):
        check(time.monotonic() < until, "replay did not finish")
        time.sleep(0.1)
        status = request(graph_url)["node"]
    check(status["state"] == "EOS", "hardware replay failed")
    journal = request(graph_url + "/events")
    events = journal["items"]
    limits = [e for e in events if e["kind"] == "limit"]
    check(
        [(e["transition"], e["frame"]["pts_ms"]) for e in limits] == [("OPEN", 2000), ("RECOVER", 7000)],
        "limit regression",
    )
    for event in limits:
        if event["evidence"]:
            r = client.get(graph_url + "/events/" + event["id"] + "/evidence")
            r.raise_for_status()
            check(r.content.startswith(b"\xff\xd8"), "expected a JPEG")
            atomic_file(out / (event["transition"].lower() + ".jpg"), r.content)
    indication = next(e for e in events if e["kind"] == "indicator" and e["transition"] == "CHANGE")
    check(indication["evidence"], "missing indicator evidence")
    image = client.get(graph_url + "/events/" + indication["id"] + "/evidence").raise_for_status()
    atomic_file(out / "indicator.jpg", image.content)
    instruments = request(graph_url + "/instruments")
    check(len(instruments) == 3, "missing instrument samples")
    ack = {"consumer": "panel-test", "cursor": journal["next"]}
    request(graph_url + "/ack", ack)
    check(
        not request(graph_url + "/events?consumer=panel-test")["items"], "consumer offset not persisted"
    )
    metrics = status["metrics"]
    check(
        metrics["sources"]["process"]["nvdec"] and metrics["analysis"]["frames"] == 20,
        "expected NVDEC and PTS sampling",
    )
    check(not metrics["outbox"]["failed"], "outbox failure")
    result = {
        "capabilities": capabilities,
        "metrics": metrics,
        "events": events,
        "instruments": instruments,
    }
    atomic_file(out / "result.json", canonical(result))
    return result


def demo(out: Path):
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    with tempfile.TemporaryDirectory(prefix="ais-demo-", dir="/tmp") as location:
        home = Path(location)
        clip = create(home)
        key = issue(home, "demo", Principal(tenant="lab", test=True, role="admin"))
        with (out / "run.log").open("w") as log, launch(home, 0, output=log) as (url, _):
            headers = {"Authorization": "Bearer " + key.read_text().strip()}
            with httpx.Client(base_url=url, headers=headers, trust_env=False, timeout=45) as client:
                result = exercise(client, out)
        render(out, clip, result)
        return result


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="fresh directory for the test report")
    args = p.parse_args()
    out = args.out or ROOT / "output" / ("panel-" + time.strftime("%Y%m%d-%H%M%S"))
    try:
        result = demo(out)
    except (OSError, ValueError, RuntimeError, httpx.HTTPError) as e:
        raise SystemExit(f"Demo failed ({e}), see {out}/run.log") from None
    print(result["capabilities"]["sdk"], "· NVDEC 100 帧 · 20 帧分析 · 事件读取与确认通过")
    for e in result["events"]:
        if e["kind"] in ("reading", "limit", "indicator"):
            b = e["body"]
            value = b.get("raw", b.get("value", b.get("reason", b.get("state", ""))))
            print(
                f"{e['frame']['pts_ms'] / 1000:4.1f}s  {e['subject']:<10} {e['kind']:<10} {e['transition']:<9}",
                value,
            )
    print("离线报告", out / "index.html")


if __name__ == "__main__":
    main()
