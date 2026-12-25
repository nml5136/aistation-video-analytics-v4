"""JetLinks station integration. Only the foreground launcher may opt in to restarts."""

from __future__ import annotations

import csv
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import Field
from starlette.background import BackgroundTask

from .auth import Principal
from .common import Name, Strict, canonical, check, identifier, now_ms, sha
from .compiler import source_file
from .journal import database

RESTART = "/v4/station/restart"


class RelaySource(Strict):
    ref: str = Field(pattern=r"^jl-[0-9a-f]{40}$")
    origin: str = Field(max_length=512)
    app: str = Field(pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,127}$")
    stream: str = Field(pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,255}$")


class Restart(Strict):
    instance: Name


def relay_origin(value: str) -> str:
    url = urlsplit(value)
    check(
        value.isascii()
        and value == value.strip()
        and re.fullmatch(r"rtsps?://(?:[A-Za-z0-9_.-]+|\[[0-9a-fA-F:]+\])(?::[0-9]{1,5})?/?", value)
        and url.hostname
        and url.port != 0,
        "expected an RTSP relay origin without user info or path",
    )
    return value.rstrip("/")


def pin_source(home: Path, p: Principal, body: RelaySource, allowed: list[str]):
    """References are immutable. The caller can only name streams on an approved relay."""
    if body.origin not in allowed:
        raise HTTPException(403, "relay not approved")
    target = source_file(home, p.tenant, body.ref)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    check(target.parent.resolve().is_relative_to(home / "sources"), "invalid station source directory")
    data = {"test": p.test, "uri": f"{body.origin}/{body.app}/{body.stream}"}
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".station-")
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(canonical(data))
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(tmp, target)
        except FileExistsError:
            try:
                same = (
                    not target.is_symlink()
                    and target.is_file()
                    and target.stat().st_size <= 4096
                    and json.loads(target.read_bytes()) == data
                )
            except (ValueError, OSError):
                same = False
            if not same:
                raise HTTPException(409, "reference already in use") from None
    finally:
        Path(tmp).unlink(missing_ok=True)
    return {"ref": body.ref}


def number(s):
    try:
        n = float(s)
        if math.isfinite(n):
            return n
    except ValueError:
        pass
    return None


def gpus():
    query = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        return [
            {
                "index": int(index),
                "name": name.strip(),
                "utilization": number(busy),
                "memory_used_mib": number(used),
                "memory_total_mib": number(total),
                "temperature_c": number(temp),
                "power_w": number(power),
            }
            for index, name, busy, used, total, temp, power in csv.reader(
                result.stdout.splitlines()[:32], skipinitialspace=True
            )
        ]
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error):
        return []


def cpu():
    stats = [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
    return sum(stats), stats[3] + stats[4]


class Resources:
    def __init__(self, home):
        self.home = home
        self.lock = threading.Lock()
        self.last = None
        self.updated = 0.0
        self.born = time.monotonic()

    def sample(self):
        # Sample once per station, even if multiple operators open the dashboard.
        with self.lock:
            if self.last is not None and time.monotonic() - self.updated < 2:
                return self.last
            result = {
                "gpus": gpus(),
                "sampled_at": now_ms(),
                "uptime_s": int(time.monotonic() - self.born),
            }
            try:
                disk = shutil.disk_usage(self.home)
                result.update(disk_used_mib=disk.used // 2**20, disk_total_mib=disk.total // 2**20)
                values = {
                    line.split(":")[0]: int(line.split()[1])
                    for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith(("MemTotal:", "MemAvailable:"))
                }
                total = values["MemTotal"]
                result.update(
                    memory_total_mib=total // 1024,
                    memory_used_mib=(total - values["MemAvailable"]) // 1024,
                )
                t0, i0 = cpu()
                time.sleep(0.12)
                t1, i1 = cpu()
                if t1 > t0:
                    result["cpu_percent"] = round(max(0, min(100, 100 * (1 - (i1 - i0) / (t1 - t0)))), 1)
            except (OSError, KeyError, ValueError, IndexError):
                pass
            self.last, self.updated = result, time.monotonic()
            return result


class Gate:
    def __init__(self):
        self.lock = threading.Lock()
        self.writes = 0
        self.draining = False


class WriteGate:
    """Do not race a restart against an accepted write on either namespace."""

    def __init__(self, app, gate):
        self.app = app
        self.gate = gate

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] == RESTART:
            return await self.app(scope, receive, send)
        with self.gate.lock:
            busy = self.gate.draining
            if not busy:
                self.gate.writes += 1
        if busy:
            return await JSONResponse({"detail": "station restarting"}, 409)(scope, receive, send)
        try:
            await self.app(scope, receive, send)
        finally:
            with self.gate.lock:
                self.gate.writes -= 1


def occupied(owner):
    # A service restart impacts the entire instance, including other tenants and spaces.
    with database(owner.db) as db:
        return any(
            db.execute(query).fetchone()
            for query in (
                "SELECT 1 FROM desired WHERE target='RUNNING' LIMIT 1",
                "SELECT 1 FROM deployments WHERE status='PREPARED' LIMIT 1",
                (
                    "SELECT 1 FROM rollouts WHERE state IN "
                    "('READY','APPLYING','OBSERVING','ROLLING_BACK','ROLLBACK_PENDING') LIMIT 1"
                ),
            )
        )


def register_station(app, home: Path, owner, access, admin):
    gate = Gate()
    resources = Resources(home)
    handles = [identifier(n) for n in json.loads(os.getenv("AIS_STATION_ADMINS", "[]"))]
    relays = [relay_origin(s) for s in json.loads(os.getenv("AIS_STATION_RELAYS", "[]"))]
    restart_fd = int(os.getenv("AIS_STATION_RESTART_FD", "-1"))
    if restart_fd >= 0:
        app.add_middleware(WriteGate, gate=gate)

    def managed(request: Request, p: Principal):
        if p.role != "admin" or not handles:
            return False
        digest = sha(request.headers.get("authorization", "").partition(" ")[2].encode())
        for handle in handles:
            entry = home / "access" / (handle + ".json")
            if entry.is_file() and secrets.compare_digest(
                digest, json.loads(entry.read_bytes())["sha256"]
            ):
                return True
        return False

    @app.get("/v4/station")
    def identity(request: Request, p: Principal = Depends(access)):
        trusted = managed(request, p)
        return {
            "principal": p.model_dump(),
            "resources": p.role == "admin",
            "restart": trusted and restart_fd >= 0,
            "relays": relays if trusted else [],
        }

    @app.get("/v4/station/resources")
    def metrics(request: Request, p: Principal = Depends(admin)):
        enabled = restart_fd >= 0 and managed(request, p)
        return {
            **resources.sample(),
            "restart": enabled,
            "busy": occupied(owner()) if enabled else False,
            "instance": owner().node.capabilities()["instance"],
        }

    @app.post("/v4/station/sources")
    def source(body: RelaySource, request: Request, p: Principal = Depends(admin)):
        if not managed(request, p):
            raise HTTPException(403, "station provisioning disabled")
        return pin_source(home, p, body, relays)

    @app.post(RESTART, status_code=202)
    def restart(body: Restart, request: Request, p: Principal = Depends(admin)):
        if restart_fd < 0 or not managed(request, p):
            raise HTTPException(403, "restart disabled")
        service = owner()
        with gate.lock:
            if gate.draining or gate.writes:
                raise HTTPException(409, "station busy")
            with service.lock:
                if service.node.capabilities()["instance"] != body.instance:
                    raise HTTPException(409, "station instance changed")
                if occupied(service):
                    raise HTTPException(409, "running tasks or rollouts")
                gate.draining = True
        # The inherited one-way pipe reaches this launcher's own children only.
        return JSONResponse(
            {"accepted": True, "instance": body.instance},
            status_code=202,
            background=BackgroundTask(os.write, restart_fd, b"R"),
        )
