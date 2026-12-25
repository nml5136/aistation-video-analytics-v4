import asyncio
import io
import json
import os
import subprocess
from contextlib import ExitStack
from unittest.mock import Mock

import httpx
import pytest
from aistation.api import app_for
from aistation.auth import Principal, issue
from aistation.controller import Controller
from aistation.journal import database
from aistation.station_api import RESTART, gpus, relay_origin


def test_station_operations(home, monkeypatch):
    def identity(name, role):
        token = issue(home, name, Principal(tenant="lab", test=True, role=role))
        return {"Authorization": "Bearer " + token.read_text().strip()}

    node = Mock()
    node.capabilities.return_value = {"instance": "fresh"}
    controller = Controller(home, node)
    trusted = identity("trusted", "admin")
    admin = identity("admin", "admin")
    reader = identity("reader", "read")
    uri = "rtsp://127.0.0.1:8554"
    body = {"origin": uri, "app": "live", "stream": "west", "ref": "jl-" + "1" * 40}

    async def exercise(fd):
        monkeypatch.setenv("AIS_STATION_ADMINS", json.dumps(["trusted"]))
        monkeypatch.setenv("AIS_STATION_RELAYS", json.dumps([uri]))
        monkeypatch.setenv("AIS_STATION_RESTART_FD", str(fd))
        app = app_for(home, controller, False)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://station"
            ) as client,
        ):
            assert (await client.get("/v4/station")).status_code == 401
            limited = (await client.get("/v4/station", headers=reader)).json()
            assert limited["principal"]["test"] and not limited["restart"] and not limited["relays"]
            assert (await client.get("/v4/station/resources", headers=reader)).status_code == 403
            path = "/v4/station/sources"
            assert (await client.post(path, headers=admin, json=body)).status_code == 403
            for key, value, code in [
                ("origin", "rtsp://other", 403),
                ("stream", "../x", 422),
                ("ref", "cam1", 422),
            ]:
                assert (
                    await client.post(path, headers=trusted, json={**body, key: value})
                ).status_code == code
            for _ in range(2):
                assert (await client.post(path, headers=trusted, json=body)).status_code == 200
            assert (
                await client.post(path, headers=trusted, json={**body, "stream": "other"})
            ).status_code == 409
            ref = home / "sources" / "lab" / (body["ref"] + ".json")
            assert json.loads(ref.read_bytes()) == {"test": True, "uri": uri + "/live/west"}
            assert ref.stat().st_mode & 0o777 == 0o600
            ref.write_bytes(b"broken")
            assert (await client.post(path, headers=trusted, json=body)).status_code == 409
            assert ref.read_bytes() == b"broken"

            async def restart(headers, expected="fresh"):
                return (
                    await client.post(RESTART, headers=headers, json={"instance": expected})
                ).status_code

            assert await restart(admin) == 403
            assert await restart(trusted, "old") == 409
            with database(controller.db) as db:
                db.execute("INSERT INTO desired VALUES ('remote',0,'gas',1,'RUNNING',0)")
            assert await restart(trusted) == 409
            with database(controller.db) as db:
                db.execute("DELETE FROM desired")
            assert await restart(trusted) == 202
            assert await restart(trusted) == 409
            assert (await client.post(path, headers=trusted, json=body)).status_code == 409

    with ExitStack() as stack:
        reader_fd, writer_fd = os.pipe()
        stack.callback(os.close, reader_fd)
        stack.callback(os.close, writer_fd)
        os.set_blocking(reader_fd, False)
        asyncio.run(exercise(writer_fd))
        assert os.read(reader_fd, 16) == b"R"


def test_empty_gpu_query_is_not_zero(monkeypatch):
    def missing(*args, **kwargs):
        raise subprocess.TimeoutExpired("nvidia-smi", timeout=2)

    monkeypatch.setattr(subprocess, "run", missing)
    assert gpus() == []
    sample = io.StringIO("0, GPU, 19, 827, 12288, 38, [N/A]")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Mock(stdout=sample.read()))
    [gpu] = gpus()
    assert gpu["power_w"] is None and gpu["utilization"] == 19 and gpu["memory_used_mib"] == 827


@pytest.mark.parametrize(
    "address", ["http://host", "rtsp://u:p@host", "rtsp://host/a", "rtsp://host?key=x", "rtsp://host:0"]
)
def test_relay_allowlist(address):
    with pytest.raises(ValueError):
        relay_origin(address)
