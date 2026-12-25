"""Finite loopback endurance test. Does not contact a site camera or external service."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

from aistation.common import check
from aistation.compiler import register_source
from aistation.controller import Controller
from aistation.journal import Scope
from aistation.schema import Graph

ROOT = Path(__file__).resolve().parents[1]


def wait_for(test, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        result = test()
        if result:
            return result
        time.sleep(0.1)
    raise TimeoutError("fixture not ready")


@contextlib.contextmanager
def start(args, log, home):
    with log.open("w") as file:
        p = subprocess.Popen(
            args, env={**os.environ, "AIS_HOME": str(home)}, stdout=file, stderr=subprocess.STDOUT
        )
        try:
            yield p
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            if p.returncode:
                raise RuntimeError(log.read_text(errors="replace")[-900:])


def rss(pid):
    field = {
        "VmRSS": "worker_rss_kib",
        "RssAnon": "worker_anonymous_kib",
        "RssFile": "worker_file_kib",
        "RssShmem": "worker_shared_kib",
        "Threads": "threads",
    }
    stats = {}
    root = Path(f"/proc/{pid}")
    for line in (root / "status").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in field:
            stats[field[name]] = int(value.split()[0])
    stats["descriptors"] = len(list((root / "fd").iterdir()))
    try:
        listing = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        )
        values = [
            int(v)
            for line in listing.splitlines()
            for p, v in [line.split(",", 1)]
            if int(p) == pid and v.strip().isdigit()
        ]
        if values:
            stats["worker_gpu_mib"] = sum(values)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return stats


def prepare_codecs(home: Path, seconds: int, streams: int):
    """Only prepares controlled, video-only publisher fixtures. No software decode in the node."""
    check(seconds <= 120, "SDK replay is limited to 120s")
    sample = Path(os.environ["DS_ROOT"]) / "samples/streams/sample_1080p_h264.mp4"
    check(sample.is_file(), "missing SDK road sample")
    for codec in ("h264", "hevc")[: min(streams, 2)]:
        seed = home / ("segment-" + codec + ".mp4")
        options = (
            ["-c:v", "libx264"]
            if codec == "h264"
            else [
                "-c:v",
                "libx265",
                "-x265-params",
                "log-level=error:pools=2:frame-threads=2:bframes=0:scenecut=0",
            ]
        )
        # Force one IDR per second to exercise pre/post recording independently of the SDK sample's long GOP.
        base = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "2"]
        subprocess.run(
            [
                *base,
                "-i",
                sample,
                "-an",
                "-t",
                "12",
                "-vf",
                "fps=25,format=yuv420p",
                *options,
                "-threads",
                "2",
                "-preset",
                "ultrafast",
                "-g",
                "25",
                "-bf",
                "0",
                "-crf",
                "26",
                seed,
            ],
            check=True,
            timeout=180,
        )
        subprocess.run(
            [
                *base,
                "-stream_loop",
                "-1",
                "-i",
                seed,
                "-t",
                str(seconds + 12),
                "-map",
                "0:v:0",
                "-c",
                "copy",
                home / (codec + ".mp4"),
            ],
            check=True,
            timeout=60,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact")
    parser.add_argument(
        "--sdk-1080p",
        action="store_true",
        help="Alternate H.264 and HEVC copies of a 12s SDK segment at 1080p25, limit 120s",
    )
    parser.add_argument("--seconds", type=int, default=900)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.environ.get("AIS_MODEL_ROOT", os.environ.get("AIS_HOME", "state"))),
    )
    parser.add_argument("--build", type=Path, default=Path(os.environ.get("AIS_BUILD", "build")))
    parser.add_argument("--streams", type=int, default=1)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--clip-interval", type=int, default=60)
    parser.add_argument("--live-slots", type=int, default=0)
    parser.add_argument(
        "--queue", type=int, default=4, help="Per-source queue of sampled frames, 1 to 64"
    )
    parser.add_argument("--timeout-us", type=int, default=40000)
    a = parser.parse_args()
    check(
        1 <= a.streams <= 16
        and 1 <= a.queue <= 64
        and 10 <= a.seconds
        and 1 <= a.interval <= 20
        and 8 <= a.clip_interval <= 3600,
        "invalid endurance parameters",
    )
    with (
        tempfile.TemporaryDirectory(prefix="ais-test-", dir="/tmp") as tmp,
        contextlib.ExitStack() as stack,
    ):
        home = Path(tmp)
        (home / "artifacts").symlink_to((a.model_root / "artifacts").resolve())
        key = Scope("soak", True, "fixture")
        controller = Controller(home)
        stack.callback(controller.close)
        codecs = {}
        if a.sdk_1080p:
            prepare_codecs(home, a.seconds, a.streams)
        sources = []
        bindings = []
        for i in range(a.streams):
            ref = f"local{i}"
            log = home / (ref + ".log")
            codecs[ref] = "hevc" if a.sdk_1080p and i % 2 else "h264"
            camera_args = ["--sample", codecs[ref]] if a.sdk_1080p else []
            stack.enter_context(
                start(
                    [
                        os.getenv("AIS_GI_PYTHON", "/usr/bin/python3"),
                        ROOT / "tools/rtsp_fixture.py",
                        *camera_args,
                    ],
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
            register_source(home, key.tenant, ref, uri, True)
            sources.append(
                {
                    "id": ref,
                    "ref": ref,
                    "silence_ms": 3000,
                    "quality": {"dark": 0, "contrast": 0, "sharpness": 0},
                }
            )
            bindings.extend(
                [
                    {
                        "id": f"entry{i}",
                        "code": "V01",
                        "source": ref,
                        "root": "person",
                        "period_ms": 200,
                        "evidence": False,
                    },
                    {
                        "id": f"health{i}",
                        "code": "V08b",
                        "source": ref,
                        "root": "heartbeat",
                        "mode": "health",
                        "period_ms": 500,
                        "evidence": False,
                    },
                    {
                        "id": f"inspect{i}",
                        "code": "INSPECT",
                        "source": ref,
                        "root": "inspection",
                        "mode": "pulse",
                        "period_ms": a.clip_interval * 1000,
                        "evidence": True,
                        "review": True,
                        "record": True,
                    },
                ]
            )
        worker = stack.enter_context(
            start([a.build.resolve() / "ais-node", "serve"], home / "worker.log", home)
        )
        wait_for(lambda: (home / "run/node.sock").is_socket(), 10)
        spec = Graph(
            graph=key.graph,
            test=True,
            sources=sources,
            models=[{"id": "scene", "mode": "primary", "artifact": a.artifact}],
            nodes=[
                {"id": "person", "op": "objects", "model": "scene", "labels": ["person"]},
                {"id": "heartbeat", "op": "heartbeat"},
                {"id": "inspection", "op": "inspect"},
            ],
            bindings=bindings,
            pipeline={
                "tracker": "nvdcf",
                "pre_sec": 2,
                "post_sec": 2,
                "live_slots": a.live_slots,
                "queue": a.queue,
                "timeout_us": a.timeout_us,
            },
        )
        controller.apply(key.tenant, spec, 0)

        def metrics():
            s = controller.node.inspect(key)
            check(s["state"] == "RUNNING" and s["revision"] == 1, "unexpected worker state")
            m = s["metrics"]
            analysis = m["analysis"]
            return {
                "elapsed": round(time.monotonic() - start_time, 2),
                **rss(worker.pid),
                "frames": analysis["frames"],
                "detections": analysis["detections"],
                "decoded": sum(d["decoded"] for d in m["sources"].values()),
                "frames_by_source": analysis["frames_by_source"],
                "calls": analysis["planned_engine_calls"],
                "nvinfer_images": analysis["nvinfer_images"],
                "nvdec_sources": sum(s["nvdec"] for s in m["sources"].values()),
                "topology_slots": m["live_slots"],
                "queue": a.queue,
                "decoded_lifetime_p95_upper_us": analysis["timing"]
                .get("decoded_to_outbox", {})
                .get("lifetime_p95_upper_us"),
                "latency_p95_us": analysis["timing"].get("mux_to_outbox", {}).get("p95_us"),
                "decoded_p95_us": analysis["timing"].get("decoded_to_outbox", {}).get("p95_us"),
                "decoded_p99_us": analysis["timing"].get("decoded_to_outbox", {}).get("p99_us"),
                "batch_histogram": analysis["batch_histogram"],
                "invalid_pts": sum(d["invalid_pts"] for d in m["sources"].values()),
                "drops": sum(d["dropped_overload"] for d in m["sources"].values()),
                "reconnects": sum(d["reconnects"] for d in m["sources"].values()),
                "late": analysis["rules"].get("late", 0),
                "gaps": analysis["rules"].get("gaps", 0),
                "clips": m["clips"],
                "clip_errors": m["clip_failures"] + analysis["clip_errors"],
                "jpeg_errors": analysis["jpeg_errors"],
                "outbox_failed": m["outbox"]["failed"],
            }

        start_time = time.monotonic()
        while (left := start_time + a.seconds - time.monotonic()) > 0:
            time.sleep(min(left, a.interval))
            controller.reconcile_once()
            m = metrics()
            print(json.dumps(m), flush=True)
            check(
                not m["outbox_failed"] and not m["clip_errors"] and not m["jpeg_errors"],
                "evidence or outbox error",
            )
        stopped = controller.stop(key, 1)
        snapshot = stopped["metrics"]
        with contextlib.closing(sqlite3.connect(home / "events.db")) as db:
            rows = db.execute("""SELECT e.source,c.path FROM events e LEFT JOIN clips c
                  ON c.token=e.clip AND c.tenant=e.tenant AND c.test=e.test AND c.graph=e.graph
                  WHERE e.code='INSPECT'""").fetchall()
            integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
            files = {path: src for src, path in rows if path}
            count = 0
            played = {}
            sizes = (1920, 1080) if a.sdk_1080p else (640, 360)
            durations = []
            for relative, src in files.items():
                file = home / relative
                meta = json.loads(
                    subprocess.check_output(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-select_streams",
                            "v:0",
                            "-show_entries",
                            "stream=codec_name,width,height,duration",
                            "-of",
                            "json",
                            file,
                        ],
                        timeout=10,
                    )
                )
                stream = meta["streams"][0]
                check(
                    stream["codec_name"] == codecs[src]
                    and (stream["width"], stream["height"]) == sizes
                    and float(stream["duration"]) > 0.5,
                    "unplayable stream",
                )
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-xerror",
                        "-threads",
                        "1",
                        "-i",
                        file,
                        "-an",
                        "-f",
                        "null",
                        "-",
                    ],
                    check=True,
                    timeout=30,
                )
                count += 1
                played[codecs[src]] = played.get(codecs[src], 0) + 1
                durations.append(float(stream["duration"]))
            final = {
                "timing": snapshot["analysis"]["timing"],
                "input_decoded": sum(v["decoded"] for v in snapshot["sources"].values()),
                "selected": sum(v["selected"] for v in snapshot["sources"].values()),
                "scheduled_images": snapshot["analysis"]["nvinfer_images"]["scene"],
                "frames_after_drain": snapshot["analysis"]["frames_by_source"],
                "overload": sum(v["dropped_overload"] for v in snapshot["sources"].values()),
                "selected_by_source": {s: v["selected"] for s, v in snapshot["sources"].items()},
                "overload_by_source": {s: v["dropped_overload"] for s, v in snapshot["sources"].items()},
                "analysed": snapshot["analysis"]["frames"],
                "size": list(sizes),
                "codecs": played,
                "min_duration": min(durations, default=0),
                "people_events": db.execute("SELECT count(*) FROM events WHERE code='V01'").fetchone()[
                    0
                ],
                "events": db.execute("SELECT count(*) FROM events").fetchone()[0],
                "clip_requests": len(rows),
                "clips": db.execute("SELECT count(*) FROM clips").fetchone()[0],
                "playable": count,
                "broken_requests": db.execute("SELECT count(*) FROM clip_failures").fetchone()[0],
                "image_failures": snapshot["outbox"]["evidence_failures"],
                "missing": sum(path is None for _, path in rows),
                "integrity": integrity,
                "clip_errors": snapshot["clip_failures"] + snapshot["analysis"]["clip_errors"],
                "pending_writes": snapshot["outbox"]["pending"],
                "state": stopped["state"],
            }
            print(json.dumps(final), flush=True)
            check(
                stopped["state"] == "STOPPED" and not final["pending_writes"] and integrity == "ok",
                "drain failed",
            )
            check(
                final["selected"] - final["overload"] == final["scheduled_images"] == final["analysed"]
                and all(
                    v["selected"] - v["dropped_overload"] == final["frames_after_drain"].get(s, 0)
                    for s, v in snapshot["sources"].items()
                ),
                "in-flight frame lost on stop",
            )
            check(
                not final["missing"]
                and not final["broken_requests"]
                and not final["image_failures"]
                and not final["clip_errors"]
                and len(rows) == count == final["clips"],
                "missing final clip",
            )
        if a.sdk_1080p:
            check(m["detections"] > 0 and final["people_events"] > 0, "no tracked people in SDK scene")
        check(
            len(m["frames_by_source"]) == a.streams
            and min(m["frames_by_source"].values()) >= a.seconds * 5 * 0.95
            and not final["overload"],
            "sampling below target or overload drops observed",
        )
        check(
            m["clips"] >= a.streams
            and not m["reconnects"]
            and not m["late"]
            and not m["invalid_pts"]
            and not m["gaps"]
            and m["nvdec_sources"] == a.streams
            and m["nvinfer_images"]["scene"] >= m["frames"],
            "clip or timing regression",
        )


if __name__ == "__main__":
    main()
