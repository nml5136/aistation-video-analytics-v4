"""A16. Paired GPU replay of the exact same plan on two adjacent binary distributions."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import subprocess
import tempfile
import threading
from pathlib import Path

from aistation.common import atomic_file, check, hash_file
from aistation.models import load_engine

from tools.live_probe import rss
from tools.scale_probe import once


@contextlib.contextmanager
def watch(pid, stats):
    done = threading.Event()
    observations = []

    def sample():
        proc = Path("/proc") / str(pid)
        while not done.is_set():
            try:
                fields = (proc / "stat").read_text().split()
                ticks = int(fields[13]) + int(fields[14])
                values = rss(pid)
                observations.append((values, ticks))
            except OSError:
                return
            done.wait(0.16)

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join(5)
    check(
        observations and any(r.get("worker_gpu_mib") for r, _ in observations),
        "no process-level GPU samples",
    )
    stats.update(
        samples=len(observations),
        sampled_rss_mib=round(max(r.get("worker_rss_kib", 0) for r, _ in observations) / 1024, 2),
        sampled_gpu_mib=max(r.get("worker_gpu_mib", 0) for r, _ in observations),
        sampled_cpu_s=round(max(t for _, t in observations) / os.sysconf("SC_CLK_TCK"), 3),
    )


def characterize(samples):
    return {
        field: statistics.median(r[field] for r in samples)
        for field in (
            "frames_per_s_including_start",
            "p95_us",
            "duration_s",
            "mean_batch",
            "sampled_rss_mib",
            "sampled_gpu_mib",
            "sampled_cpu_s",
        )
    }


def run(a):
    check(1 <= a.streams <= 32 and 1 <= a.repeats <= 20, "invalid load")
    model = load_engine(a.model_root, a.artifact)
    builds = {"v4": a.baseline.resolve(), "candidate": a.candidate.resolve()}
    sign = {
        key: {f: hash_file(p / f) for f in ["ais-node", "libais_parsers.so"]}
        for key, p in builds.items()
    }
    check(sign["v4"]["ais-node"] != sign["candidate"]["ais-node"], "same executable")
    report = {
        "method": "Warm both once, alternate execution order per pair. Duplicate offline streams. Timing includes startup and drain. Sampled memory per worker. No accuracy claim.",
        "gpu": subprocess.check_output(
            [
                "nvidia-smi",
                "--id=0",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        "source": a.video.name,
        "source_sha": hash_file(a.video),
        "artifact": a.artifact,
        "model": model.id,
        "batch": model.batch,
        "precision": model.precision,
        "trt": model.trt,
        "binaries": sign,
        "tracker": a.tracker,
        "period_ms": a.period_ms,
        "streams": a.streams,
        "runs": [],
    }
    seen = set()
    with tempfile.TemporaryDirectory(prefix="ais-paired-") as folder:
        # Use one root for both executables so that even URI references and plan bytes match.
        home = Path(folder)
        for i in range(a.repeats + 1):
            order = list(builds)
            if i % 2 == 0:
                order.reverse()
            for key in order:
                stats = {}
                row = once(
                    home,
                    a.model_root.resolve(),
                    builds[key] / "ais-node",
                    a.video.resolve(),
                    a.artifact,
                    a.streams,
                    "nv12",
                    a.tracker,
                    a.period_ms,
                    lambda pid, stats=stats: watch(pid, stats),
                )
                check(not row["jpeg_errors"] and not row["overload_drops"], "unreliable comparison")
                seen.add(
                    (row["sampled"], row["decoded"], hash_file(home / f"scale-{a.streams}-nv12.json"))
                )
                check(len(seen) == 1, "different input plan, decoded frame count or inference count")
                if i:
                    report["runs"].append({"pair": i, "side": key, **row, **stats})
                print(
                    key,
                    i,
                    row["frames_per_s_including_start"],
                    row["p95_us"],
                    stats["sampled_gpu_mib"],
                    flush=True,
                )
    check(hash_file(a.video) == report["source_sha"], "clip changed")
    for k, p in builds.items():
        check(all(hash_file(p / f) == h for f, h in sign[k].items()), "executable changed")
    report["identical_plan"] = True
    report["sampled"], report["decoded"], report["plan_sha"] = seen.pop()
    report["median"] = medians = {
        k: characterize([v for v in report["runs"] if v["side"] == k]) for k in builds
    }
    report["candidate_delta_percent"] = {
        f: round(100 * (medians["candidate"][f] / v - 1), 3) for f, v in medians["v4"].items() if v
    }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("artifact")
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, default=Path(os.getenv("AIS_BUILD", "build")))
    p.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.getenv("AIS_MODEL_ROOT", os.getenv("AIS_HOME", "state"))),
    )
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--streams", type=int, default=8)
    p.add_argument("--period-ms", type=int, default=200)
    p.add_argument("--tracker", choices=["nvdcf", "nvsort", "iou"], default="nvdcf")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = run(a)
    atomic_file(a.out, (json.dumps(report, indent=2) + "\n").encode(), 0o644)
    print(json.dumps(report["median"], indent=2))


if __name__ == "__main__":
    main()
