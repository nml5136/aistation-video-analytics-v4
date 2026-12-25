"""Short deterministic decode/mux scale smoke test. Not a capacity rating.

Each path is a distinct copy of the SAME bitstream. Decoder, batch and stream
identity are exercised. Counted throughput includes initialization and drain.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from aistation.common import check, hash_file
from aistation.compiler import compile_graph, register_source
from aistation.schema import Graph


def once(home, bank, binary, source, digest, n, surface, tracker, period, monitor=None):
    graph = f"scale-{n}-{surface}"
    media = home / "media"
    media.mkdir(exist_ok=True)
    if not (home / "artifacts").exists():
        (home / "artifacts").symlink_to(bank / "artifacts")
    cams = []
    bindings = []
    for i in range(n):
        cam = f"s{i}"
        path = media / (cam + source.suffix)
        if not path.is_file():
            shutil.copyfile(source, path)
        register_source(home, "benchmark", cam, path.as_uri(), True, replace=True)
        cams.append({"id": cam, "ref": cam})
        bindings.append(
            {
                "id": cam,
                "code": "scale",
                "root": "cars",
                "source": cam,
                "period_ms": period,
                "evidence": False,
                "hold_ms": 800,
            }
        )
    spec = Graph(
        graph=graph,
        pipeline={"tracker": tracker, "surface": surface},
        sources=cams,
        models=[{"id": "scene", "artifact": digest, "mode": "primary"}],
        nodes=[{"id": "cars", "op": "objects", "labels": ["person", "car", "truck"], "model": "scene"}],
        bindings=bindings,
    )
    data, _ = compile_graph(spec, home, "benchmark", 1)
    path = home / f"{graph}.json"
    path.write_bytes(data)
    result = home / f"{graph}-snapshot.json"
    start = time.monotonic()
    env = {**os.environ, "AIS_RESULT": str(result), "AIS_HOME": str(home)}
    with subprocess.Popen(
        [binary, "once", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    ) as process:
        try:
            with monitor(process.pid) if monitor else contextlib.nullcontext():
                _, error = process.communicate(timeout=240)
                duration = time.monotonic() - start
        except BaseException:
            process.kill()
            process.wait()
            raise
    check(process.returncode == 0, error[-800:])
    status = json.loads(result.read_bytes())
    check(status["state"] == "EOS", "graph did not drain")
    m = status["metrics"]
    a = m["analysis"]
    decoded = [s["decoded"] for s in m["sources"].values()]
    selected = [s["selected"] for s in m["sources"].values()]
    check(len(decoded) == n and min(decoded) > 0 and min(selected) == max(selected), "source imbalance")
    check(sum(selected) == a["frames"] == a["nvinfer_images"]["scene"], "lost sampled frames")
    check(
        len(a["frames_by_source"]) == n and all(s["nvdec"] for s in m["sources"].values()),
        "NVDEC required",
    )
    return {
        "copies": n,
        "surface": surface,
        "duration_s": round(duration, 3),
        "decoded": sum(decoded),
        "sampled": sum(selected),
        "selected_per_source": selected[0],
        "frames_per_s_including_start": round(sum(selected) / duration, 2),
        "mux_batch_histogram": a["batch_histogram"],
        "mean_batch": round(a["frames"] / a["mux_batches"], 3),
        "nvinfer_calls": a["planned_engine_calls"]["scene"],
        "p95_us": a["timing"]["mux_to_outbox"]["p95_us"],
        "jpeg_errors": a["jpeg_errors"],
        "overload_drops": sum(v["dropped_overload"] for v in m["sources"].values()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("digest")
    p.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--surface", nargs="+", choices=["nv12", "rgba"], default=["nv12"])
    p.add_argument("--period-ms", type=int, default=200)
    p.add_argument("--tracker", choices=["nvdcf", "nvsort", "iou"], default="nvdcf")
    p.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.getenv("AIS_MODEL_ROOT", os.getenv("AIS_HOME", "state"))),
    )
    p.add_argument("--build", type=Path, default=Path(os.getenv("AIS_BUILD", "build")))
    a = p.parse_args()
    check(max(a.levels) <= 64 and min(a.levels) > 0, "invalid stream count")
    print(
        json.dumps(
            {
                "method": "duplicate clip, offline replay",
                "source_sha": hash_file(a.video),
                "digest": a.digest,
                "period_ms": a.period_ms,
                "tracker": a.tracker,
            }
        ),
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="ais-scale-") as d:
        for n in a.levels:
            for fmt in a.surface:
                metrics = once(
                    Path(d),
                    a.model_root.resolve(),
                    a.build.resolve() / "ais-node",
                    a.video.resolve(),
                    a.digest,
                    n,
                    fmt,
                    a.tracker,
                    a.period_ms,
                )
                print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
