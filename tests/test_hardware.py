"""Hardware contract tests. Explicit marker selection is required, no emulated worker."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

import grpc
import httpx
import pytest
from aistation.compiler import compile_graph, register_source
from aistation.controller import Controller
from aistation.journal import Journal, Scope
from aistation.node import Node
from aistation.schema import Graph
from conftest import BUILD, ROOT
from PIL import Image

from tools.panel_fixture import create, graph

NODE = BUILD / "ais-node"
SDK = Path(os.getenv("DS_ROOT", "/opt/nvidia/deepstream/deepstream-9.2"))
BANK = Path(os.getenv("AIS_MODEL_ROOT", os.getenv("AIS_HOME", "state"))).resolve()


def until(fn, timeout=15):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = fn()
        if result:
            return result
        time.sleep(0.15)
    raise AssertionError(f"timeout after {timeout}s")


def run(home, spec):
    plan, _ = compile_graph(Graph.model_validate(spec), home, "lab", 1)
    (home / "run.json").write_bytes(plan)
    env = {**os.environ, "AIS_HOME": str(home), "AIS_RESULT": str(home / "result.json")}
    rc = subprocess.run(
        [NODE, "once", home / "run.json"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert rc.returncode == 0, rc.stderr[-1400:]
    result = json.loads((home / "result.json").read_bytes())
    assert result["state"] == "EOS"
    assert not result["metrics"]["outbox"]["failed"]
    return result["metrics"]


def engine(home, name):
    root = BANK / "artifacts"
    assert root.is_dir(), "set AIS_MODEL_ROOT to the directory containing artifacts/"
    if not (home / "artifacts").exists():
        (home / "artifacts").symlink_to(root)
    choices = []
    for f in root.glob("*/manifest.json"):
        m = json.loads(f.read_bytes())
        if m["id"] == name:
            choices.append((m["batch"], f.parent.name))
    assert choices, f"build {name} from the matching recipe"
    return max(choices)[1]


@pytest.mark.gpu
def test_real_sensor_mix(tmp_path):
    home = tmp_path
    create(home)
    spec = graph()
    spec["bindings"][0]["review"] = True
    m = run(home, spec)
    metrics = m["analysis"]
    assert m["sources"]["process"]["nvdec"] and m["sources"]["process"]["decoded"] == 100
    assert metrics["frames"] == 20 and not metrics["nvinfer_images"] and metrics["jpeg_errors"] == 0
    scope = Scope("lab", True, "panel")
    j = Journal(home)
    records = j.events(scope)["items"]
    pressure = [r for r in records if r["kind"] == "reading" and r["subject"] == "PI-101"]
    temp = [r for r in records if r["subject"] == "TI-102"]
    assert len(pressure) == 10 and len(temp) == 5
    assert [v["frame"]["pts_ms"] for v in pressure if v["transition"] == "INVALID"] == [3000, 4000]
    assert {e["body"].get("raw") for e in temp if e["transition"] == "GOOD"} == {"-03.2"}
    assert temp[2]["body"]["reason"] == "DOT_MISSING" and "value" not in temp[2]["body"]
    assert pressure[0]["body"]["value"] == pytest.approx(0.8, abs=0.02)
    assert pressure[5]["body"]["value"] == pytest.approx(0.4, abs=0.02)
    assert [r["transition"] for r in records if r["kind"] == "indicator"] == ["CHANGE"]
    limits = [r for r in records if r["kind"] == "limit"]
    assert [(r["transition"], r["frame"]["pts_ms"]) for r in limits] == [
        ("OPEN", 2000),
        ("RECOVER", 7000),
    ]
    assert len(j.reviews(scope, limits[0]["id"])) == 1
    with sqlite3.connect(home / "events.db") as db:
        assert db.execute("SELECT count(*) FROM review_frames").fetchone()[0] == 2
    with Image.open(j.evidence(scope, limits[0]["id"])) as im:
        assert im.size == (960, 540)


def source(home, filename, ref):
    media = SDK / "samples/streams" / filename
    assert media.is_file(), f"missing SDK sample {filename}"
    register_source(home, "lab", ref, media.resolve().as_uri(), True)


@pytest.mark.gpu
def test_real_dual_codec_batch(tmp_path):
    source(tmp_path, "sample_qHD.mp4", "a")
    source(tmp_path, "sample_1080p_h265.mp4", "b")
    digest = engine(tmp_path, "yolox-s")
    spec = {
        "graph": "mixed",
        "sources": [{"id": s, "ref": s} for s in ("a", "b")],
        "pipeline": {"trace": True, "tracker": "nvdcf"},
        "models": [{"id": "scene", "artifact": digest, "mode": "primary"}],
        "nodes": [
            {"id": "vehicle", "op": "objects", "model": "scene", "labels": ["person", "car", "truck"]}
        ],
        "bindings": [
            {
                "id": s,
                "code": "test",
                "root": "vehicle",
                "source": s,
                "period_ms": 500,
                "evidence": False,
            }
            for s in ("a", "b")
        ],
    }
    m = run(tmp_path, spec)
    assert all(x["nvdec"] and x["decoded"] > 1000 for x in m["sources"].values())
    analysis = m["analysis"]
    assert analysis["batch_histogram"]["2"] >= 1
    assert analysis["nvinfer_images"]["scene"] == analysis["frames"]
    with sqlite3.connect(tmp_path / "events.db") as db:
        actual = db.execute("""SELECT source,json_extract(frame,'$.width'),json_extract(frame,'$.height'),count(*),
            sum(json_array_length(facts,'$.objects')) FROM trace GROUP BY 1,2,3 ORDER BY 1""").fetchall()
    assert [x[:3] for x in actual] == [("a", 960, 540), ("b", 1920, 1080)]
    assert all(r[3] > 85 and r[4] > 100 for r in actual)
    assert analysis["timing"]["decoded_to_outbox"]["samples"] == analysis["frames"]
    for stage in ("nvinfer.scene", "nvtracker"):
        value = analysis["timing"][stage]
        assert value["samples"] == analysis["frames"]
        assert value["calls"] == analysis["mux_batches"]
        assert 0 < value["lifetime_p95_upper_us"] <= value["max_us"] <= value["sum_us"]
        assert value["cumulative_us"][-1][1] <= value["calls"]
    with sqlite3.connect(tmp_path / "events.db") as db:
        tags = db.execute("""SELECT source, min(json_extract(frame,'$.epoch')),
           count(distinct json_extract(frame,'$.decoded_ordinal')),count(*),
           min(json_extract(frame,'$.decoded_ms')) from trace group by source""").fetchall()
    assert len(tags) == 2 and all(t[1] > 0 and t[2] == t[3] and t[4] > 0 for t in tags)


@pytest.mark.gpu
def test_real_multirate_person_inference(tmp_path):
    source(tmp_path, "sample_1080p_h265.mp4", "input")
    models = [
        {"id": k, "artifact": engine(tmp_path, n), "mode": mode}
        for k, n, mode in [
            ("scene", "yolox-s", "primary"),
            ("ppe", "ppe-helmet-workwear-v1", "frame"),
            ("attr", "smoking-cls-v1", "person"),
            ("pose", "pose-s", "person"),
        ]
    ]
    spec = {
        "graph": "multi",
        "sources": [{"id": "cam", "ref": "input"}],
        "models": models,
        "pipeline": {"trace": True},
        "nodes": [
            {"id": "person", "op": "objects", "model": "scene", "labels": ["person"]},
            {
                "id": "helmet",
                "op": "associate",
                "model": "ppe",
                "part": "head",
                "positive": "helmet",
                "negative": "no_helmet",
                "deps": ["person"],
            },
            {"id": "cue", "op": "attribute", "model": "attr", "label": "smoking", "deps": ["person"]},
            {"id": "fall", "op": "fall", "pose": "pose", "deps": ["person"]},
        ],
        "bindings": [
            {
                "id": x,
                "code": "TEST",
                "root": x,
                "source": "cam",
                "period_ms": 200 if x == "person" else 500,
                "evidence": False,
            }
            for x in ("person", "helmet", "cue", "fall")
        ],
    }
    m = run(tmp_path, spec)["analysis"]
    assert m["nvinfer_images"]["scene"] > m["nvinfer_images"]["ppe"] * 2
    assert m["full_frame_skips"] > 100
    for model in ("scene", "ppe"):
        assert m["timing"]["nvinfer." + model]["samples"] == m["nvinfer_images"][model]
    pose = m["specialists"]["pose"]
    attr = m["specialists"]["attr"]
    assert pose["crops"] == attr["crops"] > 20 and pose["batches"] < pose["crops"]
    with sqlite3.connect(tmp_path / "events.db") as db:
        joined = db.execute("""SELECT count(*) FROM trace,json_each(facts,'$.objects') o
            WHERE json_array_length(o.value,'$.pose')=17 AND json_extract(o.value,'$.track')!=''
            AND json_extract(o.value,'$.attributes.attr.label') IS NOT NULL""").fetchone()[0]
    assert joined == pose["crops"]


@contextlib.contextmanager
def process(args, log, env):
    with log.open("a") as fd:
        p = subprocess.Popen(args, env=env, stdout=fd, stderr=subprocess.STDOUT)
        try:
            yield p
        finally:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
                try:
                    p.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                    pytest.fail("process failed to shut down")
            if p.returncode:
                pytest.fail(f"{Path(args[0]).name} failed ({p.returncode}): {log.read_text()[-900:]}")


@pytest.fixture
def daemon():
    # AF_UNIX path length limit is 107 bytes on Linux.
    path = Path(tempfile.mkdtemp(prefix="ais-", dir="/tmp"))
    try:
        log = path / "worker.log"
        with process([NODE, "serve"], log, {**os.environ, "AIS_HOME": str(path)}) as worker:
            until(lambda: (path / "run/node.sock").is_socket())
            yield path, worker
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.mark.gpu
def test_real_private_rpc(daemon):
    home, worker = daemon
    create(home)
    n = Node(home)
    assert "nvinfer" in n.capabilities()["plugins"]
    key = Scope("lab", True, "panel")
    data = (home / "panel.json").read_bytes()
    from aistation.common import sha

    bad = [(key, 1, 0, data, "0" * 64), (Scope("other", True, "panel"), 1, 0, data, sha(data))]
    for args in bad:
        with pytest.raises(grpc.RpcError) as exc:
            n.deploy(*args)
        assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    first = n.deploy(key, 1, 0, data, sha(data))
    until(lambda: n.inspect(key)["state"] == "EOS")
    assert first["digest"] == n.deploy(key, 1, 0, data, sha(data))["digest"]
    after = n.inspect(key)
    assert after["metrics"]["analysis"]["frames"] == 20
    with pytest.raises(grpc.RpcError) as exc:
        n.stop(key, 2)
    assert exc.value.code() == grpc.StatusCode.ABORTED
    assert worker.poll() is None
    assert n.stop(key, 1)["state"] == "STOPPED"
    n.close()


@contextlib.contextmanager
def camera(home, port=0):
    path = home / f"rtsp-{port}-{time.monotonic_ns()}.out"
    args = [
        os.environ.get("AIS_GI_PYTHON", "/usr/bin/python3"),
        ROOT / "tools/rtsp_fixture.py",
        "--port",
        str(port),
    ]
    with process(args, path, os.environ.copy()) as server:

        def uri():
            if server.poll() is not None:
                raise RuntimeError(path.read_text())
            return next((x for x in path.read_text().splitlines() if x.startswith("rtsp://")), None)

        yield until(uri, timeout=7)


def live_graph():
    return Graph(
        graph="loopback",
        test=True,
        sources=[
            {
                "id": "feed",
                "ref": "local",
                "silence_ms": 1800,
                "quality": {"dark": 0, "contrast": 0, "sharpness": 0},
            }
        ],
        pipeline={"tracker": "off", "trace": True, "pre_sec": 2, "post_sec": 2},
        nodes=[{"id": "health", "op": "heartbeat"}, {"id": "inspect", "op": "inspect"}],
        bindings=[
            {
                "id": "health",
                "code": "V08b",
                "source": "feed",
                "root": "health",
                "mode": "health",
                "period_ms": 500,
                "evidence": False,
            },
            {
                "id": "inspect",
                "code": "scene",
                "source": "feed",
                "root": "inspect",
                "mode": "pulse",
                "period_ms": 6000,
                "review": True,
                "record": True,
            },
        ],
    )


@pytest.mark.live
def test_rtsp_disconnect_smart_record_and_hot_change(daemon):
    from urllib.parse import urlsplit

    home, _ = daemon
    control = Controller(home)
    scope = Scope("lab", True, "loopback")

    def status():
        return control.node.inspect(scope)

    def source_state():
        return status()["metrics"]["sources"]["feed"]

    with camera(home) as uri:
        port = urlsplit(uri).port
        register_source(home, "lab", "local", uri, True)
        spec = live_graph()
        assert control.apply("lab", spec, 0)["state"] == "RUNNING"
        until(lambda: status()["metrics"]["clips"] >= 1)
        events = control.journal.events(scope)["items"]
        first = next(x for x in events if x["clip"])
        file = control.journal.evidence(scope, first["id"], clip=True)
        info = subprocess.check_output(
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
            ]
        )
        video = json.loads(info)["streams"][0]
        assert video["codec_name"] == "h264" and video["width"] == 640 and float(video["duration"]) > 1
        before = source_state()["decoded"]
        first_stamp = status()["metrics"]["analysis"]["latest"]["feed"]["stamp"]
        spec.bindings[1].period_ms = 8000
        control.apply("lab", spec, 1)
        until(lambda: status()["metrics"]["analysis"]["rules"]["revision"] == 2)
        assert source_state()["decoded"] >= before
        control.rollback(scope, 1, 2)
        until(lambda: status()["metrics"]["analysis"]["rules"]["revision"] == 3)
        assert source_state()["decoded"] > before
    until(lambda: source_state()["offline"])
    with camera(home, port) as uri2:
        assert uri == uri2
        until(lambda: not source_state()["offline"] and source_state()["reconnects"] == 1, timeout=30)

        def faults():
            return control.journal.events(scope, kind="stream")["items"]

        until(lambda: len(faults()) >= 2)
        down, up = faults()
        assert down["transition"] == "OPEN" and down["body"]["incident"] == up["body"]["incident"]
        assert up["transition"] == "RECOVER"

        def new_frame():
            latest = status()["metrics"]["analysis"]["latest"]["feed"]["stamp"]
            return latest if latest["session"] != first_stamp["session"] else None

        resumed = until(new_frame, timeout=12)
        assert (
            resumed["epoch"] > first_stamp["epoch"]
            and resumed["decoded_ordinal"] > first_stamp["decoded_ordinal"]
        )
        stopped = control.stop(scope, 3)
        events = [e for e in control.journal.events(scope)["items"] if e["code"] == "scene"]
        assert stopped["state"] == "STOPPED", (
            stopped["detail"],
            (home / "worker.log").read_text()[-800:],
        )
        assert all(e["clip_status"] in ("FAILED", "READY") for e in events)
        failures = [e for e in events if e["clip_status"] == "FAILED"]
        for event in failures:
            assert event["body"]["clip_error"] in (
                "STREAM_INTERRUPTED",
                "INVALID_RECORDING",
                "FINALIZE_TIMEOUT",
                "SMART_RECORD_UNAVAILABLE",
            )
            with pytest.raises(FileNotFoundError):
                control.journal.evidence(scope, event["id"], clip=True)
        assert events[-1]["frame"]["session"] == resumed["session"]
        assert events[-1]["clip_status"] == "READY", [
            (e["frame"]["pts_ms"], e["clip_status"], e["body"].get("clip_error")) for e in events
        ]
        recovered_clip = control.journal.evidence(scope, events[-1]["id"], clip=True)
        assert recovered_clip != file
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-threads",
                "1",
                "-i",
                recovered_clip,
                "-an",
                "-f",
                "null",
                "-",
            ],
            timeout=30,
            check=True,
        )
    control.close()


@pytest.mark.live
def test_lease_expiry_and_source_ownership(daemon):
    home, _ = daemon
    node = Node(home, ttl_ms=4800)
    with camera(home) as uri:
        register_source(home, "lab", "local", uri, True)
        spec = live_graph()
        spec.bindings[1].record = False
        scope = Scope("lab", True, spec.graph)
        data, sha = compile_graph(spec, home, "lab", 1)
        node.deploy(scope, 1, 0, data, sha)
        spec.graph = "other"
        data2, sha2 = compile_graph(spec, home, "lab", 1)
        key = Scope("lab", True, "other")
        with pytest.raises(grpc.RpcError) as exc:
            node.deploy(key, 1, 0, data2, sha2)
        assert exc.value.code() == grpc.StatusCode.FAILED_PRECONDITION
        until(lambda: node.inspect(scope)["state"] == "EXPIRED", timeout=10)
        assert node.deploy(key, 1, 0, data2, sha2)["state"] == "RUNNING"
        node.stop(key, 1)
    node.close()


@pytest.mark.gpu
def test_real_registered_analog_rejects_wrong_reference(tmp_path):
    from tools.calibrate import sample
    from tools.panel_fixture import target

    create(tmp_path)
    spec = graph()
    first = Graph.model_validate(spec).points[0]
    anchors = [[40, 40, 24, 24], [192, 192, 24, 24]]
    calibrated = sample(target(0), first, anchors, "r2")
    spec["points"][0] = calibrated.model_dump()
    run(tmp_path, spec)
    for bad in [False, True]:
        if bad:
            spec["graph"] = "misaligned"
            spec["points"][0]["version"] = "r3"
            spec["points"][0]["anchors"][0]["pixels"] = [255 - v for v in calibrated.anchors[0].pixels]
            run(tmp_path, spec)
        items = Journal(tmp_path).events(Scope("lab", True, spec["graph"]), kind="reading")["items"]
        records = [x["body"] for x in items if x["subject"] == "PI-101"]
        assert len(records) == 10
        if bad:
            assert all(not x["valid"] and "value" not in x for x in records)
            assert records[0]["reason"] == "MISREGISTERED"
        else:
            assert sum(x["valid"] for x in records) == 8
            assert records[0]["registration"]["anchors"] == 2
            assert records[0]["value"] == pytest.approx(0.8, abs=0.02)


@pytest.mark.live
def test_stop_during_record_never_acknowledges_unfinished_clip(daemon):
    home, _ = daemon
    control = Controller(home)
    key = Scope("lab", True, "loopback")
    with camera(home) as uri:
        register_source(home, "lab", "local", uri, True)
        spec = live_graph()
        control.apply("lab", spec, 0)

        def pending():
            entries = control.journal.events(key)["items"]
            return next((e for e in entries if e["clip_status"] == "PENDING"), None)

        request = until(pending)
        assert not request["clip"]
        stopped = control.stop(key, 1)
        assert stopped["state"] == "STOPPED"
        status = stopped["metrics"]
        assert status["clip_failures"] == 0 and not status["outbox"]["pending"]
        assert status["sources"]["feed"]["selected"] == status["analysis"]["frames"]
        events = control.journal.events(key)["items"]
        complete = next(e for e in events if e["id"] == request["id"])
        assert complete["clip_status"] == "READY" and complete["clip"]
        clip = control.journal.evidence(key, request["id"], clip=True)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-threads", "1", "-i", clip, "-an", "-f", "null", "-"],
            timeout=30,
            check=True,
        )
    control.close()


@pytest.mark.live
def test_bad_physical_replacement_restores_live_graph(daemon):
    home, _ = daemon
    key = Scope("lab", True, "loopback")
    c = Controller(home)
    try:
        with camera(home) as uri:
            register_source(home, "lab", "local", uri, True)
            spec = live_graph()
            spec.bindings[1].record = False
            first = c.apply("lab", spec, 0)
            until(lambda: c.node.inspect(key)["metrics"]["analysis"]["frames"] > 0)

            def stamp():
                return c.node.inspect(key)["metrics"]["analysis"]["latest"]["feed"]["stamp"]

            session = stamp()["session"]
            invalid = home / "invalid.mp4"
            invalid.write_bytes(b"not a media file")
            register_source(home, "lab", "bad-file", invalid.as_uri(), True)
            candidate = spec.model_copy(deep=True)
            candidate.sources[0].ref = "bad-file"
            with pytest.raises(grpc.RpcError) as exc:
                c.apply("lab", candidate, 1)
            assert exc.value.code() == grpc.StatusCode.FAILED_PRECONDITION
            status = c.status(key)
            assert status["revision"] == 1 and status["node"]["digest"] == first["digest"]
            assert [r["status"] for r in c.history(key)] == ["REJECTED", "ACCEPTED"]
            until(lambda: c.node.inspect(key)["state"] == "RUNNING")
            until(lambda: c.node.inspect(key)["metrics"]["analysis"]["frames"] > 1)
            assert stamp()["session"] != session
            assert c.stop(key, 1)["state"] == "STOPPED"
    finally:
        c.close()


@pytest.mark.live
def test_live_graph_recovered_across_private_process_restart():
    with tempfile.TemporaryDirectory(prefix="ais-recovery-", dir="/tmp") as tmp:
        home = Path(tmp)
        key = Scope("lab", True, "loopback")
        with camera(home) as uri:
            register_source(home, "lab", "local", uri, True)
            spec = live_graph()
            spec.bindings[1].record = False
            last = None
            for incarnation in (1, 2):
                with process(
                    [NODE, "serve"],
                    home / f"node-{incarnation}.log",
                    {**os.environ, "AIS_HOME": str(home)},
                ):
                    until(lambda: (home / "run/node.sock").is_socket())
                    c = Controller(home)
                    try:
                        if incarnation == 1:
                            first = c.apply("lab", spec, 0)
                        else:
                            c.reconcile_once()
                        until(lambda c=c: c.node.inspect(key)["metrics"]["analysis"]["frames"] >= 1)
                        status = c.status(key)
                        assert status["node"]["digest"] == first["digest"] and status["revision"] == 1
                        observed = status["node"]["metrics"]["analysis"]["latest"]["feed"]["stamp"]
                        assert observed["session"] != last
                        last = observed["session"]
                        if incarnation == 2:
                            c.stop(key, 1)
                    finally:
                        c.close()


@pytest.mark.live
def test_worker_shutdown_drains_independent_recording_graphs(daemon):
    """SIGTERM before post-roll completes must close both independent compressed branches."""
    home, worker = daemon
    control = Controller(home)
    try:
        with contextlib.ExitStack() as stack:
            graphs = []
            for name in ("east", "west"):
                uri = stack.enter_context(camera(home))
                register_source(home, "lab", name, uri, True)
                spec = live_graph()
                spec.graph = name
                spec.sources[0].ref = name
                spec.pipeline.post_sec = 30
                spec.bindings[1].period_ms = 60000
                spec.bindings[1].max_gap_ms = 120000
                control.apply("lab", spec, 0)
                graphs.append(Scope("lab", True, name))

            def inspect(key):
                return [e for e in control.journal.events(key)["items"] if e["code"] == "scene"]

            until(lambda: all(inspect(key) for key in graphs))
            assert all(inspect(key)[0]["clip_status"] == "PENDING" for key in graphs)
            begin = time.monotonic()
            worker.terminate()
            assert worker.wait(timeout=12) == 0
            assert time.monotonic() - begin < 8, "post-roll wait was serialized across graphs"
            for key in graphs:
                (event,) = inspect(key)
                assert event["clip_status"] == "READY"
                clip = control.journal.evidence(key, event["id"], clip=True)
                assert key.graph in clip.parts
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-xerror",
                        "-threads",
                        "1",
                        "-i",
                        clip,
                        "-an",
                        "-f",
                        "null",
                        "-",
                    ],
                    timeout=30,
                    check=True,
                )
    finally:
        control.close()


@pytest.mark.gpu
def test_documented_cli_workflow():
    """Exercise the shipping launcher, CLI, HTTP, UDS, real GPU, and rollback in a new home."""
    with tempfile.TemporaryDirectory(prefix="ais-cli-", dir="/tmp") as directory:
        home = Path(directory)
        station = ROOT / "station"
        env = {**os.environ, "AIS_HOME": directory, "AIS_PORT": "0"}

        def command(*args, parse=True):
            result = subprocess.run(
                [station, *args], check=False, env=env, capture_output=True, text=True, timeout=55
            )
            assert result.returncode == 0, (result.stderr[-600:], result.stdout[-600:])
            return json.loads(result.stdout) if parse else result.stdout.strip()

        path = command("cli", "init", parse=False)
        assert path == str(home / "access/lab.token")
        command("cli", "--credential", "monitor", "init", "--role", "read", parse=False)
        command("tool", "panel_fixture", parse=False)
        log = home / "launcher.log"
        with process([station, "start"], log, env) as launcher:

            def port():
                assert launcher.poll() is None, log.read_text()[-900:]
                return next(
                    (
                        s.rsplit(":", 1)[1]
                        for s in log.read_text().splitlines()
                        if s.startswith("AIStation V4 ready ")
                    ),
                    None,
                )

            env["AIS_PORT"] = until(port, timeout=35)
            assert "nvtracker" in command("cli", "--credential", "monitor", "capabilities")["plugins"]
            assert command("cli", "graphs") == []
            path = str(ROOT / "profiles/graphs/panel.json")
            check = command("cli", "validate", path)
            deployed = command("cli", "apply", path)
            assert deployed["revision"] == 1 and deployed["digest"] == check["digest"]
            until(lambda: command("cli", "status", "panel")["node"]["state"] == "EOS")
            with httpx.Client(trust_env=False, timeout=5) as api:
                metrics = (
                    api.get(
                        "http://127.0.0.1:" + env["AIS_PORT"] + "/v4/metrics",
                        headers={
                            "Authorization": "Bearer "
                            + (home / "access/monitor.token").read_text().strip()
                        },
                    )
                    .raise_for_status()
                    .text
                )
            group = 'graph="panel",test="1",stage="decoded_to_outbox"'
            assert f'ais_stage_duration_seconds_bucket{{{group},le="+Inf"}} 20\n' in metrics
            assert f"ais_stage_duration_seconds_count{{{group}}} 20\n" in metrics
            assert "nvinfer." not in metrics and "nvtracker" not in metrics
            assert command("cli", "instruments", "panel")
            assert command("cli", "events", "panel")["items"]
            assert command("cli", "versions", "panel")[0]["status"] == "ACCEPTED"
            assert (
                command("cli", "rollback", "panel", "--expected", "1", "--revision", "1")["revision"]
                == 2
            )
            until(lambda: command("cli", "status", "panel")["node"]["state"] == "EOS")
            assert command("cli", "stop", "panel", "--expected", "2")["state"] == "STOPPED"
        assert not (home / "run/node.sock").exists()


def growing_graph(digest, *names):
    return Graph(
        graph="yard",
        pipeline={"tracker": "nvdcf", "live_slots": 4, "trace": True, "timeout_us": 120000},
        sources=[{"id": s, "ref": s, "silence_ms": 2200} for s in names],
        models=[{"id": "scene", "artifact": digest, "mode": "primary"}],
        nodes=[{"id": "person", "op": "objects", "model": "scene", "labels": ["person"]}],
        bindings=[
            {
                "id": "detect-" + s,
                "source": s,
                "code": "V01",
                "root": "person",
                "evidence": False,
                "period_ms": 200,
                "max_gap_ms": 450,
            }
            for s in names
        ],
    )


@pytest.mark.live
def test_adaptive_mux_preserves_nvdcf_graph_on_camera_changes(daemon):
    home, worker = daemon
    control = Controller(home)
    digest = engine(home, "yolox-s")
    scope = Scope("lab", True, "yard")

    def apply(rev, *names):
        return control.apply("lab", growing_graph(digest, *names), rev)

    def current():
        x = control.node.inspect(scope)
        assert x["state"] == "RUNNING", (x["detail"], (home / "worker.log").read_text()[-1400:])
        return x["metrics"]

    def progress(rev, names):
        m = current()
        a = m["analysis"]
        if a["rules"].get("revision") != rev or set(a["latest"]) != set(names):
            return None
        if min(a["frames_by_source"].get(s, 0) for s in names) < 3:
            return None
        assert set(m["sources"]) == set(names) and all(m["sources"][s]["nvdec"] for s in names)
        assert len({m["sources"][s]["mux_pad"] for s in names}) == len(names)
        return m

    def session(m, name):
        return m["analysis"]["latest"][name]["stamp"]["session"]

    try:
        with contextlib.ExitStack() as stack:
            for name in "ABC":
                register_source(home, "lab", name, stack.enter_context(camera(home)), True)
            apply(0, "A")
            one = until(lambda: progress(1, "A"))
            change = growing_graph(digest, "B", "A", "C")
            preview = control.validate(change, "lab", 1, in_place=True)
            impact = preview["impact"]
            assert impact["action"] == "SOURCES" and impact["retained_sources"] == ["A"]
            assert impact["starting_sources"] == ["B", "C"]
            assert impact["preserved_bindings"] == ["detect-A"]
            assert control.apply("lab", change, 1, in_place=True)["digest"] == preview["digest"]
            three = until(lambda: progress(2, "ABC"))
            assert three["added"] == 2 and three["pipeline_id"] == one["pipeline_id"]
            assert session(one, "A") == session(three, "A")
            assert three["sources"]["A"]["mux_pad"] == 0
            assert three["analysis"]["rules"]["preserved"] >= 1
            drop = control.validate(growing_graph(digest, "C", "A"), "lab", 2, in_place=True)["impact"]
            assert drop["stopping_sources"] == ["B"]
            apply(2, "C", "A")
            two = until(lambda: progress(3, "CA"))
            assert two["sources"]["C"]["mux_pad"] == three["sources"]["C"]["mux_pad"] == 2
            assert two["removed"] == 1
            apply(3, "A", "C", "B")
            again = until(lambda: progress(4, "ACB"))
            assert session(again, "B") != session(three, "B")
            assert again["sources"]["B"]["mux_pad"] == 1
            apply(4, "C", "B", "A")
            ordered = until(lambda: progress(5, "ABC"))
            assert session(again, "B") == session(ordered, "B")
            assert session(ordered, "A") == session(one, "A")
            assert session(ordered, "C") == session(three, "C")
            assert ordered["pipeline_id"] == one["pipeline_id"]
            assert ordered["sources"]["A"]["decoded"] > one["sources"]["A"]["decoded"]
            assert not ordered["sources"]["A"]["reconnects"]
            assert ordered["analysis"]["nvinfer_images"]["scene"] >= ordered["analysis"]["frames"]
            assert ordered["analysis"]["rules"]["late"] == 0
            assert sum(v for k, v in ordered["analysis"]["batch_histogram"].items() if int(k) > 1) > 0
            replace = growing_graph(digest, "A", "B", "C")
            replace.pipeline.tracker = "nvsort"
            preview = control.validate(replace, "lab", 5)
            assert preview["impact"]["action"] == "REBUILD"
            assert preview["impact"]["retained_sources"] == []
            with pytest.raises(grpc.RpcError) as exc:
                control.apply("lab", replace, 5, in_place=True)
            assert exc.value.code() == grpc.StatusCode.FAILED_PRECONDITION
            still = current()
            assert still["pipeline_id"] == one["pipeline_id"]
            unchanged = growing_graph(digest, "C", "B", "A")
            preview = control.validate(unchanged, "lab", 5, in_place=True)
            assert preview["revision"] == 7 and preview["impact"]["action"] == "POLICY"
            assert control.apply("lab", unchanged, 5, in_place=True)["digest"] == preview["digest"]
            stopped = control.stop(scope, 7)
            assert stopped["state"] == "STOPPED"
            for name, src in stopped["metrics"]["sources"].items():
                done = stopped["metrics"]["analysis"]["frames_by_source"][name]
                assert src["selected"] == done + src["dropped_overload"]
            assert worker.poll() is None
    except Exception:
        print((home / "worker.log").read_text()[-1800:])
        raise
    finally:
        control.close()


@pytest.mark.live
def test_new_camera_without_video_rejected_while_original_keeps_running(daemon):
    import socket

    home, _ = daemon
    digest = engine(home, "yolox-s")
    control = Controller(home)
    scope = Scope("lab", True, "yard")
    try:
        with camera(home) as uri, socket.socket() as blocked:
            blocked.bind(("127.0.0.1", 0))
            register_source(home, "lab", "A", uri, True)
            register_source(
                home, "lab", "B", f"rtsp://127.0.0.1:{blocked.getsockname()[1]}/absent", True
            )
            control.apply("lab", growing_graph(digest, "A"), 0)

            def current():
                return control.status(scope)["node"]

            until(lambda: current()["metrics"]["analysis"]["frames"] >= 2)
            before = current()
            with pytest.raises(grpc.RpcError) as exc:
                control.apply("lab", growing_graph(digest, "A", "B"), 1)
            assert exc.value.code() == grpc.StatusCode.FAILED_PRECONDITION
            after = current()
            assert after["revision"] == 1 and after["state"] == "RUNNING"
            assert after["metrics"]["rejected_adds"] == 1
            assert before["metrics"]["pipeline_id"] == after["metrics"]["pipeline_id"]
            assert (
                before["metrics"]["analysis"]["latest"]["A"]["stamp"]["session"]
                == after["metrics"]["analysis"]["latest"]["A"]["stamp"]["session"]
            )
            assert after["metrics"]["analysis"]["frames"] > before["metrics"]["analysis"]["frames"]
            assert set(after["metrics"]["sources"]) == {"A"}
            assert control.stop(scope, 1)["state"] == "STOPPED"
    finally:
        control.close()


@pytest.mark.gpu
def test_combined_meter_and_gate_share_pipeline_without_cross_inference(tmp_path):
    from aistation.presets import compose, fleet

    create(tmp_path)
    source(tmp_path, "sample_720p.mp4", "gate-entry")
    engine(tmp_path, "yolox-s")
    gate = compose(tmp_path, ROOT / "profiles/graphs/gate.yaml", [], ["scene=yolox-s"], [])
    panel = Graph.model_validate(graph())
    combined = fleet("mixed-station", {"field": panel, "gate": gate})
    metrics = run(tmp_path, combined.model_dump())
    analysis = metrics["analysis"]
    assert analysis["frames_by_source"]["field"] == 20
    assert analysis["nvinfer_images"]["scene"] == analysis["frames_by_source"]["gate"] > 0
    assert analysis["full_frame_skips"] == 20
    assert all(s["nvdec"] for s in metrics["sources"].values())
    assert analysis["batch_histogram"].get("2", 0) > 0
    records = Journal(tmp_path).events(Scope("lab", True, "mixed-station"), limit=500)["items"]
    readings = [e for e in records if e["kind"] == "reading"]
    assert len(readings) == 15 and all(e["frame"]["source"] == "field" for e in readings)
    assert {
        e["body"].get("raw") for e in readings if e["subject"] == "TI-102" and e["transition"] == "GOOD"
    } == {"-03.2"}
    assert [e["frame"]["pts_ms"] for e in records if e["kind"] == "limit"] == [2000, 7000]
    with sqlite3.connect(tmp_path / "events.db") as db:
        rejected = db.execute("""SELECT count(*) FROM trace WHERE
                (source='field' AND (json_array_length(facts,'$.evaluated')>0 OR json_array_length(facts,'$.objects')>0))
                OR (source='gate' AND EXISTS(SELECT 1 FROM json_each(facts,'$.readings')))""").fetchone()[
            0
        ]
        assert rejected == 0
