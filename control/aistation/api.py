"""AIStation 4 control server. One process per private AIS_HOME."""

from __future__ import annotations

import fcntl
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import grpc
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field

from . import __version__
from .auth import Principal, authorize
from .catalog_api import register_catalog_api
from .common import Name, Strict, check, identifier
from .controller import Conflict, Controller
from .journal import Scope
from .rollout import register_rollout_api
from .schema import Graph
from .station_api import register_station


class Apply(Strict):
    graph: Graph
    require_in_place: bool = False
    expected: int = Field(ge=0, lt=2**63)


class Revision(Strict):
    expected: int = Field(ge=1, lt=2**63)


class Rollback(Revision):
    require_in_place: bool = False
    revision: int = Field(ge=1, lt=2**63)


class Ack(Strict):
    consumer: Name
    cursor: int = Field(ge=1, lt=2**63)


class Review(Strict):
    task: Name = "event"


def app_for(home: Path, controller=None, background: bool = True):
    home = home.resolve()
    holder = {}

    @asynccontextmanager
    async def lifespan(app):
        (home / "run").mkdir(mode=0o700, parents=True, exist_ok=True)
        with (home / "run/control.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            owner = controller or Controller(home)
            holder["owner"] = owner
            if background:
                owner.start()
            try:
                yield
            finally:
                if controller is None or background:
                    owner.close()

    app = FastAPI(
        title="AIStation 场站视频分析",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    bearer = HTTPBearer(auto_error=False)

    def owner() -> Controller:
        return holder["owner"]

    def access(c: HTTPAuthorizationCredentials | None = Depends(bearer)):
        p = authorize(home, c.credentials) if c else None
        if p is None:
            raise HTTPException(
                status_code=401, detail="unauthorized", headers={"WWW-Authenticate": "Bearer"}
            )
        return p

    def admin(p: Principal = Depends(access)):
        if p.role != "admin":
            raise HTTPException(status_code=403, detail="admin role required")
        return p

    def scope(name: str, p: Principal):
        return Scope(p.tenant, p.test, identifier(name))

    def allowed(p: Principal, graph: Graph):
        if p.test != graph.test:
            raise HTTPException(status_code=403, detail="namespace mismatch")

    def detail(code, msg):
        return JSONResponse(status_code=code, content={"detail": msg})

    @app.exception_handler(RequestValidationError)
    async def schema_error(request: Request, exc: RequestValidationError):
        return detail(
            422,
            [{"path": ".".join(str(x) for x in e["loc"]), "message": e["msg"]} for e in exc.errors()][
                :20
            ],
        )

    @app.exception_handler(Conflict)
    async def conflict(request: Request, exc: Conflict):
        return detail(409, str(exc))

    @app.exception_handler(ValueError)
    async def invalid(request: Request, exc: ValueError):
        return detail(422, str(exc)[:240])

    @app.exception_handler(FileNotFoundError)
    async def absent(request: Request, exc: FileNotFoundError):
        return detail(404, "resource unavailable")

    @app.exception_handler(grpc.RpcError)
    async def rpc_error(request: Request, exc: grpc.RpcError):
        code = exc.code()
        status = {
            grpc.StatusCode.INVALID_ARGUMENT: 422,
            grpc.StatusCode.ABORTED: 409,
            grpc.StatusCode.ALREADY_EXISTS: 409,
            grpc.StatusCode.NOT_FOUND: 404,
            grpc.StatusCode.FAILED_PRECONDITION: 409,
        }.get(code, 503)
        return detail(status, exc.details()[:180] if status != 503 else "worker unavailable")

    register_station(app, home, owner, access, admin)
    register_catalog_api(app, home, owner, access, admin)
    register_rollout_api(app, owner, access, admin)

    @app.get("/healthz")
    def health():
        return {"service": "aistation-control", "version": __version__, "status": "ok"}

    @app.get("/readyz")
    def ready():
        # Availability must exercise the actual worker, without exposing device
        # identities or tenant metrics to unauthenticated probes.
        capabilities = owner().node.capabilities()
        required = {"nvurisrcbin", "nvv4l2decoder", "nvstreammux", "nvinfer", "nvtracker"}
        if not capabilities["gpu"] or not required.issubset(capabilities["plugins"]):
            return detail(503, "native node unavailable")
        return {"status": "ready"}

    @app.get("/v4/capabilities")
    def caps(p: Principal = Depends(access)):
        return owner().node.capabilities()

    @app.post("/v4/validate")
    def validate(payload: Apply, p: Principal = Depends(admin)):
        allowed(p, payload.graph)
        return owner().validate(
            payload.graph, p.tenant, payload.expected, in_place=payload.require_in_place
        )

    @app.post("/v4/graphs")
    def apply(payload: Apply, p: Principal = Depends(admin)):
        allowed(p, payload.graph)
        return owner().apply(
            p.tenant, payload.graph, payload.expected, in_place=payload.require_in_place
        )

    @app.get("/v4/graphs")
    def listing(p: Principal = Depends(access)):
        return owner().graphs(p.tenant, p.test)

    @app.get("/v4/graphs/{name}")
    def status(name: str, p: Principal = Depends(access)):
        return owner().status(scope(name, p))

    @app.get("/v4/graphs/{name}/versions")
    def versions(name: str, p: Principal = Depends(access)):
        return owner().history(scope(name, p))

    @app.get("/v4/graphs/{name}/versions/{revision}")
    def spec(name: str, revision: int, p: Principal = Depends(access)):
        return json.loads(owner().version(scope(name, p), revision)["spec"])

    @app.post("/v4/graphs/{name}/rollback")
    def rollback(name: str, body: Rollback, p: Principal = Depends(admin)):
        return owner().rollback(
            scope(name, p), body.revision, body.expected, in_place=body.require_in_place
        )

    @app.post("/v4/graphs/{name}/stop")
    def stop(name: str, body: Revision, p: Principal = Depends(admin)):
        return owner().stop(scope(name, p), body.expected)

    @app.get("/v4/graphs/{name}/events")
    def events(
        name: str,
        after: int = Query(0, ge=0),
        limit: int = Query(100, ge=1, le=500),
        consumer: str | None = None,
        kind: str | None = None,
        p: Principal = Depends(access),
    ):
        return owner().journal.events(scope(name, p), after, limit, consumer, kind)

    @app.post("/v4/graphs/{name}/ack")
    def ack(name: str, body: Ack, p: Principal = Depends(access)):
        if p.role == "read":
            raise HTTPException(status_code=403, detail="consumer role required")
        return owner().journal.ack(scope(name, p), body.consumer, body.cursor)

    @app.get("/v4/graphs/{name}/instruments")
    def instruments(name: str, p: Principal = Depends(access)):
        key = scope(name, p)
        plan = json.loads(owner().version(key)["plan"])
        status = None
        if plan["live"]:
            try:
                status = owner().status(key)
            except grpc.RpcError:
                pass
        return owner().journal.readings(key, plan, status)

    @app.get("/v4/graphs/{name}/trace")
    def trace(name: str, after: int = 0, limit: int = 50, p: Principal = Depends(admin)):
        return owner().journal.trace(scope(name, p), after, limit)

    @app.get("/v4/graphs/{name}/events/{event_id}/evidence")
    def evidence(name: str, event_id: str, clip: bool = False, p: Principal = Depends(access)):
        file = owner().journal.evidence(scope(name, p), event_id, clip)
        return FileResponse(
            file,
            media_type="video/mp4" if clip else "image/jpeg",
            headers={"Cache-Control": "private, no-store"},
        )

    @app.post("/v4/graphs/{name}/events/{event_id}/reviews")
    def review(name: str, event_id: str, body: Review, p: Principal = Depends(admin)):
        return owner().journal.request_review(scope(name, p), event_id, body.task)

    @app.get("/v4/graphs/{name}/events/{event_id}/reviews")
    def reviews(name: str, event_id: str, p: Principal = Depends(access)):
        return owner().journal.reviews(scope(name, p), event_id)

    @app.get("/v4/metrics", response_class=PlainTextResponse)
    def metrics(p: Principal = Depends(access)):
        lines = ["# TYPE ais_stage_duration_seconds histogram"]
        for graph in owner().graphs(p.tenant, p.test):
            name = graph["graph"]
            info = owner().node.inspect(scope(name, p))
            if not info:
                continue
            m = info["metrics"]
            label = f'graph="{name}",test="{int(p.test)}"'
            for k in ("frames", "detections", "mux_batches", "jpeg_errors", "full_frame_skips"):
                lines.append(f"ais_{k}_total{{{label}}} {m.get('analysis', {}).get(k, 0)}")
            for k in ("warnings", "clips", "clip_failures", "added", "removed", "rejected_adds"):
                lines.append(f"ais_{k}_total{{{label}}} {m.get(k, 0)}")
            for k in ("active", "late", "gaps", "unavailable"):
                lines.append(
                    f"ais_rules_{k}{{{label}}} {m.get('analysis', {}).get('rules', {}).get(k, 0)}"
                )
            rules = m.get("analysis", {}).get("rules", {})
            for plugin, values in rules.get("extensions", {}).items():
                for k in ("calls", "failures", "skipped"):
                    lines.append(f'ais_extension_{k}_total{{{label},digest="{plugin}"}} {values[k]}')
            for model, calls in m.get("analysis", {}).get("nvinfer_images", {}).items():
                lines.append(f'ais_model_images_total{{{label},model="{model}"}} {calls}')
            for model, info in m.get("analysis", {}).get("specialists", {}).items():
                for k in ("batches", "crops", "over_limit", "empty", "ambiguous"):
                    lines.append(f'ais_specialist_{k}_total{{{label},model="{model}"}} {info.get(k, 0)}')
            for stage, v in m.get("analysis", {}).get("timing", {}).items():
                group = f'{label},stage="{stage}"'
                for quantile in (95, 99):
                    lines.append(
                        f"ais_stage_p{quantile}_seconds{{{group}}} {v[f'p{quantile}_us'] / 1e6}"
                    )
                for limit, count in v["cumulative_us"]:
                    lines.append(
                        f'ais_stage_duration_seconds_bucket{{{group},le="{limit / 1e6}"}} {count}'
                    )
                lines.append(f'ais_stage_duration_seconds_bucket{{{group},le="+Inf"}} {v["calls"]}')
                lines.append(f"ais_stage_duration_seconds_sum{{{group}}} {v['sum_us'] / 1e6}")
                lines.append(f"ais_stage_duration_seconds_count{{{group}}} {v['calls']}")
                lines.append(f"ais_stage_samples_total{{{group}}} {v['samples']}")
            for camera, v in m.get("sources", {}).items():
                for k in ("selected", "decoded", "invalid_pts", "dropped_overload", "reconnects"):
                    lines.append(f'ais_source_{k}_total{{{label},source="{camera}"}} {v[k]}')
                lines.append(f'ais_source_mux_pad{{{label},source="{camera}"}} {v.get("mux_pad", -1)}')
                lines.append(f'ais_source_offline{{{label},source="{camera}"}} {int(v["offline"])}')
        return "\n".join(lines) + "\n"

    return app


def create_app():
    os.umask(0o077)
    return app_for(Path(os.environ.get("AIS_HOME", "state")))


def main():
    import uvicorn

    port = int(os.environ.get("AIS_PORT", "18942"))
    check(1 <= port <= 65535, "invalid port")
    uvicorn.run(
        create_app(),
        host=os.environ.get("AIS_BIND", "127.0.0.1"),
        port=port,
        proxy_headers=False,
        access_log=False,
    )


if __name__ == "__main__":
    main()
