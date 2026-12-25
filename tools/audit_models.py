"""Independent all-IDR replay, comparing pre-tracker DS boxes to the original ONNX exports."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

from aistation.common import check
from aistation.compiler import compile_graph, register_source
from aistation.presets import resolve
from aistation.schema import Graph

from tools.compare_detector import compare


def audit(home, bank, media, build, source_index, fmt):
    (home / "artifacts").symlink_to((bank / "artifacts").resolve())
    clip = home / "reference.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            str(media),
            "-an",
            "-vf",
            "fps=1,scale=1280:720",
            "-vframes",
            "10",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-g",
            "1",
            "-bf",
            "0",
            "-crf",
            "13",
            "-preset",
            "veryfast",
            str(clip),
        ],
        check=True,
        timeout=100,
    )
    register_source(home, "lab", "audit", clip.as_uri(), True)
    models = []
    nodes = []
    bindings = []
    names = {"base": "yolox-s", "dfine": "dfine-n", "yolo": "yolo11n"}
    for key, name in names.items():
        models.append(
            {"id": key, "artifact": resolve(bank, name), "mode": "primary" if key == "base" else "frame"}
        )
        nodes.extend(
            [
                {"id": key, "op": "objects", "labels": ["person"], "model": key},
                {"id": key + "-people", "op": "count", "deps": [key]},
            ]
        )
        bindings.append(
            {
                "id": key,
                "code": "reference",
                "source": "testinput",
                "root": key + "-people",
                "period_ms": 1000,
                "evidence": False,
            }
        )
    graph = Graph(
        graph="audit",
        test=True,
        pipeline={"tracker": "iou", "surface": fmt, "trace": True},
        sources=[{"id": "testinput", "ref": "audit"}],
        models=models,
        nodes=nodes,
        bindings=bindings,
    )
    path = home / "plan.json"
    path.write_bytes(compile_graph(graph, home, "lab", 1)[0])
    status = home / "result.json"
    env = {**os.environ, "AIS_HOME": str(home), "AIS_RESULT": str(status)}
    job = subprocess.run(
        [build / "ais-node", "once", path],
        env=env,
        timeout=120,
        capture_output=True,
        text=True,
        check=False,
    )
    check(not job.returncode, job.stderr[-900:])
    metrics = json.loads(status.read_bytes())["metrics"]
    check(
        metrics["analysis"]["frames"] == 10 and metrics["sources"]["testinput"]["nvdec"],
        "expected 10 NVDEC frames",
    )
    results = []
    for key, name in names.items():
        result = compare(
            Path(source_index[name]),
            Path("profiles/models") / (name + ".json"),
            clip,
            home,
            "audit",
            key,
        )
        results.append(result)
        print(json.dumps(result), flush=True)
    for result in results:
        check(
            result["reference_boxes"] > 0
            and result["matched"] / result["reference_boxes"] >= 0.98
            and result["median_iou"] >= 0.95
            and result["unmatched_high_gpu"] <= 2,
            "preprocessing or engine regression",
        )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.getenv("AIS_MODEL_ROOT", os.getenv("AIS_HOME", "state"))),
    )
    p.add_argument("--build", type=Path, default=Path(os.getenv("AIS_BUILD", "build")))
    p.add_argument("--index", type=Path, default=os.getenv("AIS_ONNX_INDEX"))
    p.add_argument(
        "--source",
        type=Path,
        default=Path(os.environ.get("DS_ROOT", "/opt/nvidia/deepstream/deepstream-9.2"))
        / "samples/streams/sample_1080p_h265.mp4",
    )
    p.add_argument("--surface", choices=["nv12", "rgba"], default="nv12")
    args = p.parse_args()
    if args.index is None:
        p.error("provide --index or AIS_ONNX_INDEX")
    with tempfile.TemporaryDirectory(prefix="ais-audit-") as root:
        audit(
            Path(root),
            args.model_root.resolve(),
            args.source,
            args.build.resolve(),
            json.loads(args.index.read_bytes()),
            args.surface,
        )


if __name__ == "__main__":
    main()
