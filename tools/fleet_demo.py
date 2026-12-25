"""Exercise live DeepStream camera changes through the public API with two loopback sources."""

from __future__ import annotations

import argparse
import contextlib
import os
import tempfile
import time
from pathlib import Path

import httpx
from aistation.auth import Principal, issue
from aistation.common import atomic_file, canonical, check
from aistation.compiler import register_source
from aistation.presets import compose, fleet
from aistation.run import ROOT, launch

from tools.live_probe import start, wait_for


def gates(home: Path, stack: contextlib.ExitStack, model: str):
    cameras = {}
    for name in ("east", "west"):
        log = home / (name + ".log")
        stack.enter_context(
            start(
                [os.getenv("AIS_GI_PYTHON", "/usr/bin/python3"), ROOT / "tools/rtsp_fixture.py"],
                log,
                home,
            )
        )
        uri = wait_for(
            lambda log=log: next(
                (s for s in log.read_text().splitlines() if s.startswith("rtsp://")), None
            ),
            8,
        )
        ref = name + "-door"
        register_source(home, "lab", ref, uri, True)
        cameras[name] = compose(
            home, ROOT / "profiles/graphs/gate.yaml", [], ["scene=" + model], ["gate=" + ref]
        )
    return cameras


def exercise(client: httpx.Client, cameras: dict):
    path = "/v4/graphs/yard"
    steps = []

    def post(route, data):
        return client.post(route, json=data).raise_for_status().json()

    def snapshot(revision, count, progress):
        node = client.get(path).raise_for_status().json()["node"]
        check(node["state"] in ("STARTING", "RUNNING"), "pipeline exited")
        metrics = node["metrics"]
        a = metrics["analysis"]
        sources = metrics["sources"]
        if (
            a["rules"].get("revision") != revision
            or len(sources) != count
            or set(a["latest"]) != set(sources)
            or not all(v["nvdec"] for v in sources.values())
            or min(a["frames_by_source"].get(k, 0) for k in sources) < 3
            or sources["east"]["decoded"] <= progress
        ):
            return None
        return {
            "pipeline_id": metrics["pipeline_id"],
            "revision": revision,
            "sources": {
                name: {
                    "session": a["latest"][name]["stamp"]["session"],
                    "mux_pad": src["mux_pad"],
                    "decoded": src["decoded"],
                    "reconnects": src["reconnects"],
                    "nvdec": src["nvdec"],
                }
                for name, src in sources.items()
            },
            "planned_engine_calls": a["planned_engine_calls"],
            "frames": a["frames"],
            "added": metrics["added"],
            "removed": metrics["removed"],
        }

    single = fleet("yard", {"east": cameras["east"]}, 8)
    both = fleet("yard", cameras, 8)
    tuned = both.model_copy(deep=True)
    next(b for b in tuned.bindings if b.id == "west.enter").hold_ms = 1200
    for i, (spec, action) in enumerate(
        ((single, "START"), (both, "SOURCES"), (tuned, "POLICY"), (single, "SOURCES"))
    ):
        body = {"expected": i, "graph": spec.model_dump(), "require_in_place": i > 0}
        preview = post("/v4/validate", body)
        impact = preview["impact"]
        check(
            impact["action"] == action and impact["in_place"] == (i > 0), "unexpected restart or preview"
        )
        if i == 2:
            check(impact["initialized_bindings"] == ["west.enter"], "unrelated rules reset")
        deployed = (
            post(path + "/rollback", {"expected": i, "revision": 1, "require_in_place": True})
            if i == 3
            else post("/v4/graphs", body)
        )
        check(deployed["digest"] == preview["digest"], "deployment differs from preview")
        before = steps[-1]["sources"]["east"]["decoded"] if steps else 0
        row = wait_for(
            lambda i=i, spec=spec, before=before: snapshot(i + 1, len(spec.sources), before), 15
        )
        if steps:
            check(row["pipeline_id"] == steps[0]["pipeline_id"], "shared graph was rebuilt")
            old = steps[0]["sources"]["east"]
            check(
                all(row["sources"]["east"][k] == old[k] for k in ("session", "mux_pad", "reconnects")),
                "existing source interrupted",
            )
        row["impact"] = impact
        row["rollback_to"] = 1 if i == 3 else None
        steps.append(row)
        print(
            f"r{i + 1} {action} | {len(spec.sources)} camera(s) | {len(impact['preserved_bindings'])} rules retained | {row['frames']} frames"
        )
    check(steps[-1]["added"] == steps[-1]["removed"] == 1, "dynamic branch counts")
    stop = post(path + "/stop", {"expected": 4})
    check(stop["state"] == "STOPPED", "stop failed")
    return {
        "fixture": "loopback-rtsp",
        "shared_models": len(both.models),
        "steps": steps,
        "state": stop["state"],
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.getenv("AIS_MODEL_ROOT", os.getenv("AIS_HOME", "state"))),
    )
    parser.add_argument("--model", default="yolox-s")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or ROOT / "output" / ("fleet-" + time.strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    with (
        tempfile.TemporaryDirectory(prefix="ais-fleet-", dir="/tmp") as tmp,
        contextlib.ExitStack() as stack,
    ):
        home = Path(tmp)
        (home / "artifacts").symlink_to((args.model_root / "artifacts").resolve(strict=True))
        cameras = gates(home, stack, args.model)
        token = issue(home, "demo", Principal(tenant="lab", test=True, role="admin")).read_text().strip()
        with (
            (out / "run.log").open("w") as log,
            launch(home, 0, output=log) as (url, _),
            httpx.Client(
                base_url=url, headers={"Authorization": "Bearer " + token}, trust_env=False, timeout=55
            ) as client,
        ):
            result = exercise(client, cameras)
        atomic_file(out / "result.json", canonical(result))
        print("多路增删、独立调参和回滚验证结果保存到", out)


if __name__ == "__main__":
    main()
