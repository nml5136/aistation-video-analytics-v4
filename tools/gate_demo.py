"""End-to-end policy composition on the local SDK street sample. No site, no external VLM."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import httpx
from aistation.auth import Principal, issue
from aistation.common import atomic_file, canonical, check
from aistation.compiler import register_source
from aistation.presets import compose
from aistation.run import ROOT, launch


def exercise(client, spec, out):
    graph = "/v4/graphs/gate"

    def get(path):
        return client.get(path).raise_for_status().json()

    body = {"graph": spec.model_dump(), "expected": 0}
    validated = client.post("/v4/validate", json=body).raise_for_status().json()
    status = client.post("/v4/graphs", json=body).raise_for_status().json()
    check(status["digest"] == validated["digest"], "configuration drift")
    deadline = time.monotonic() + 180
    while status["state"] in ("STARTING", "RUNNING"):
        check(time.monotonic() < deadline, "replay did not drain")
        time.sleep(0.3)
        status = get(graph)["node"]
    check(status["state"] == "EOS", "hardware replay failed")
    metrics = status["metrics"]
    a = metrics["analysis"]
    check(
        metrics["sources"]["gate"]["nvdec"] and not metrics["outbox"]["failed"],
        "bad media or event journal",
    )
    check(
        a["frames"] == a["nvinfer_images"]["scene"] > a["nvinfer_images"]["ppe"] > 0,
        "inference schedule regression",
    )
    check(
        a["specialists"]["pose"]["crops"] == a["specialists"]["phone"]["crops"] > 0,
        "specialist join regression",
    )
    events = []
    pos = 0
    while True:
        result = get(graph + f"/events?after={pos}&limit=500")
        if not result["items"]:
            break
        events.extend(result["items"])
        pos = result["next"]
    seen = set()
    for e in events:
        if not e["evidence"] or e["code"] in seen:
            continue
        seen.add(e["code"])
        content = client.get(graph + "/events/" + e["id"] + "/evidence").raise_for_status().content
        atomic_file(out / (e["code"] + ".jpg"), content)
    atomic_file(out / "graph.json", canonical(spec.model_dump()))
    atomic_file(out / "result.json", canonical({"status": status, "events": events}))
    atomic_file(out / "metrics.prom", client.get("/v4/metrics").raise_for_status().content)
    print(
        json.dumps(
            {
                "bindings": len(spec.bindings),
                "detections": a["nvinfer_images"],
                "specialists": a["specialists"],
                "events": len(events),
                "decoded": metrics["sources"]["gate"]["decoded"],
                "sampled": a["frames"],
                "state": status["state"],
            },
            indent=2,
        )
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.getenv("AIS_MODEL_ROOT", os.getenv("AIS_HOME", "state"))),
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    video = Path(os.environ["DS_ROOT"]) / "samples/streams/sample_1080p_h265.mp4"
    out = args.out or ROOT / "output" / ("gate-" + time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    with tempfile.TemporaryDirectory(prefix="ais-gate-", dir="/tmp") as tmp:
        home = Path(tmp)
        (home / "artifacts").symlink_to((args.model_root / "artifacts").resolve(strict=True))
        register_source(home, "lab", "gate-entry", video.resolve(strict=True).as_uri(), True)
        token = issue(home, "demo", Principal(tenant="lab", test=True, role="admin")).read_text().strip()
        spec = compose(
            home,
            ROOT / "profiles/graphs/gate.yaml",
            [
                ROOT / "profiles/business" / (name + ".yaml")
                for name in ("ppe", "posture", "phone", "procedure")
            ],
            ["scene=yolox-s", "pose=pose-s", "ppe=ppe-helmet-workwear-v1", "phone=phone-detect-v1"],
            [],
        )
        with (
            (out / "run.log").open("w") as log,
            launch(home, 0, output=log) as (url, _),
            httpx.Client(
                base_url=url, headers={"Authorization": "Bearer " + token}, trust_env=False, timeout=55
            ) as client,
        ):
            exercise(client, spec, out)
        print("测试结果和首张分类证据保存到", out)


if __name__ == "__main__":
    main()
