"""Four-scene end-to-end contract exercise with isolated GPU worker and test-only catalog."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from aistation.assets import Change, Instance, ModelAsset, Ref, adapter
from aistation.catalog import Catalog, Resolution, install_plugin
from aistation.catalog_api import provenance
from aistation.common import atomic_file, canonical, check, hash_file
from aistation.compiler import graph_digests, register_source
from aistation.composition import instantiate
from aistation.controller import Controller
from aistation.journal import ROOT, Scope
from aistation.models import load_engine
from aistation.presets import read_mapping

from tools.live_probe import start, wait_for
from tools.panel_fixture import video

BUILD = Path(os.environ.get("AIS_BUILD", ROOT / "build"))
BANK = Path(os.environ.get("AIS_MODEL_ROOT", os.getenv("AIS_HOME", ROOT / "state")))
PROFILES = ROOT / "profiles" / "catalog"


def release(cat, row):
    check(cat.scope[1], "fixtures require a test namespace")
    ref = Ref(id=row["id"], version=row["version"])
    for target in ["VALIDATED", "RELEASED"]:
        row = cat.change(
            row["kind"],
            ref,
            Change(
                digest=row["digest"], expected=row["status"], target=target, reason="isolated fixture"
            ),
        )
    return ref


def fixture(home):
    panel = home / "target.mp4"
    video(panel)
    road = Path(os.environ["DS_ROOT"]) / "samples" / "streams" / "sample_qHD.mp4"
    combined = home / "combined.mp4"
    # Side by side. Draw only the extra level calibration column on the synthetic half.
    filters = (
        "[0:v]drawbox=x=820:y=100:w=64:h=200:c=white:t=fill,"
        "drawbox=x=820:y=150:w=64:h=150:c=blue:t=fill[panel];"
        "[1:v]fps=10,scale=960:540,setsar=1[road];[panel][road]hstack=inputs=2:shortest=1[v]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            panel,
            "-threads",
            "2",
            "-i",
            road,
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            filters,
            "-map",
            "[v]",
            "-an",
            "-t",
            "10",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "ultrafast",
            "-crf",
            "13",
            "-bf",
            "0",
            "-g",
            "10",
            "-pix_fmt",
            "yuv420p",
            combined,
        ],
        timeout=60,
        check=True,
    )
    register_source(home, "lab", "bench", combined.as_uri(), True)
    return hash_file(combined)


def provision(home):
    cat = Catalog(home, "lab", True)
    check(not cat.listing()["items"], "empty catalog required")
    if not (home / "artifacts").exists():
        (home / "artifacts").symlink_to((BANK / "artifacts").resolve())
    request = Instance.model_validate(read_mapping(PROFILES / "area-instance.yaml"))
    provider = request.providers["main"]
    choices = []
    for file in (home / "artifacts").glob("*/manifest.json"):
        e = load_engine(home, file.parent.name, False)
        if (e.id, e.version) == (provider.id, provider.version):
            choices.append((e.batch, file.parent.name))
    check(len(choices) == 1, "demo expects exactly one YOLOX-S 1.0.0 artifact")
    digest = choices[0][1]
    release(
        cat,
        cat.register(
            ModelAsset(
                id=provider.id,
                version=provider.version,
                title="test YOLOX-S",
                variants={"default": digest},
                capabilities={provider.capability: provider.contract},
            )
        ),
    )
    binary = BUILD / "plugins" / "level.so"
    release(
        cat,
        install_plugin(
            cat, read_mapping(ROOT / "plugins" / "level" / "manifest.yaml"), binary, hash_file(binary)
        ),
    )
    for name in ["prompt", "vlm", "policy", "dwell", "area"]:
        release(cat, cat.register(adapter.validate_python(read_mapping(PROFILES / (name + ".yaml")))))
    return instantiate(Resolution(home, "lab", True), request)


def execute(home):
    clip = fixture(home)
    graph = provision(home)
    owner = Controller(home)
    key = Scope("lab", True, graph.graph)
    try:
        preview = owner.validate(graph, "lab", 0)
        owner.apply("lab", graph, 0, pinned_digest=preview["digest"])
        stop = time.monotonic() + 75
        while True:
            node = owner.status(key)["node"]
            if node["state"] not in ("STARTING", "RUNNING"):
                break
            check(time.monotonic() < stop, "replay timeout")
            time.sleep(0.1)
        check(node["state"] == "EOS", "replay failed")
        events = owner.journal.events(key, limit=500)["items"]
        opened = [e for e in events if e["binding"] == "combined" and e["transition"] == "OPEN"]
        check(opened, "missing combined alert")
        for e in opened:
            terms = e["body"]["conditions"]
            check(
                200 <= e["frame"]["pts_ms"] < 3000
                and terms[0]["value"] > 0.65
                and terms[1]["state"] == "GREEN"
                and 73.0 < terms[2]["value"] < 77.0,
                "four-scene condition mismatch",
            )
        event = opened[0]
        history = provenance(owner, key, event["id"])
        assets = history["release_assets"]
        inventory = graph_digests(graph, home, "lab")
        check(inventory["assets"] == assets, "preflight and historical asset pins differ")
        check(
            inventory["points"] == {k: v["digest"] for k, v in history["points"].items()}
            and inventory["models"] == {m["placement"]: m["artifact"] for m in history["models"]},
            "point or model identity drift",
        )
        required = {"plugin", "model", "behavior", "template", "review", "vlm", "prompt"}
        check(
            {a["kind"] for a in assets} == required and len(history["points"]) == 3,
            "incomplete provenance",
        )
        check(
            history["reviews"][0]["status"] == "READY" and event["evidence"],
            "review depended on service",
        )
        metrics = node["metrics"]
        analysis = metrics["analysis"]
        camera = metrics["sources"]["view"]
        check(
            camera["nvdec"] and camera["decoded"] == 100 and camera["dropped_overload"] == 0,
            "media contract",
        )
        extensions = analysis["rules"]["extensions"]
        check(
            len(extensions) == 1
            and next(iter(extensions.values())) == {"calls": 10, "failures": 0, "skipped": 0},
            "plugin cadence",
        )
        check(not metrics["outbox"]["failed"] and not analysis["jpeg_errors"], "missing output")
        return {
            "method": "Test-only composite of synthetic calibrated targets and SDK street clip. VLM service offline.",
            "production_approval": False,
            "clip_sha": clip,
            "plan_sha": node["digest"],
            "decoded": camera["decoded"],
            "nvdec": camera["nvdec"],
            "frames": analysis["frames"],
            "dropped": camera["dropped_overload"],
            "nvinfer_images": analysis["nvinfer_images"],
            "plugin_calls": extensions,
            "events": len(events),
            "joint_alerts": len(opened),
            "joint_open_pts_ms": [e["frame"]["pts_ms"] for e in opened],
            "first_conditions": event["body"]["conditions"],
            "points": history["points"],
            "assets": assets,
            "review_status": history["reviews"][0]["status"],
            "steps": [s["op"] for s in history["steps"]],
            "models": history["models"],
        }
    finally:
        owner.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="ais-area-", dir="/tmp") as tmp:
        home = Path(tmp)
        with start([BUILD / "ais-node", "serve"], home / "run.log", home):
            wait_for(lambda: (home / "run" / "node.sock").is_socket(), 10)
            summary = execute(home)
    if args.out:
        atomic_file(args.out, canonical(summary) + b"\n", 0o644)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
