"""Operator tools for an AIS_HOME. Credentials and source secrets never go into graphs."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

import httpx

from .auth import Principal, issue
from .common import atomic_file, canonical, check, identifier
from .compiler import compile_graph, register_source
from .models import load_engine
from .presets import compose, fleet, pairs, read_mapping
from .schema import Graph


def load_graph(path: Path):
    return Graph.model_validate(read_mapping(path))


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", default=Path(os.environ.get("AIS_HOME", "state")), type=Path)
    p.add_argument("--tenant", default="lab")
    p.add_argument("--credential", default="lab")
    p.add_argument(
        "--live", action="store_true", help="Issue a production namespace credential or source"
    )
    sub = p.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("init")
    cmd.add_argument("--role", choices=["read", "consumer", "admin"], default="admin")
    cmd.add_argument("--rotate", action="store_true")
    cmd = sub.add_parser("source")
    cmd.add_argument("ref")
    cmd.add_argument("--file", type=Path)
    cmd.add_argument("--replace", action="store_true")
    cmd = sub.add_parser(
        "import-approval", help="import an existing offline decision and its matching report"
    )
    cmd.add_argument("receipt", type=Path)
    cmd.add_argument("report", type=Path)
    cmd = sub.add_parser(
        "digests", help="show asset, model and point identities for external verification"
    )
    cmd.add_argument("graph", type=Path)
    cmd = sub.add_parser("install-plugin", help="install a reviewed local native extension as DRAFT")
    cmd.add_argument("manifest", type=Path)
    cmd.add_argument("library", type=Path)
    cmd.add_argument("--sha256", required=True)
    cmd = sub.add_parser(
        "import-model", help="archive reviewed ONNX and build named GPU variants as DRAFT"
    )
    cmd.add_argument("definition", type=Path)
    cmd.add_argument("weights", type=Path)
    cmd = sub.add_parser("register", help="register a data-only catalog entry")
    cmd.add_argument("definition", type=Path)
    cmd = sub.add_parser("transition", help="guarded local catalog status change")
    cmd.add_argument("kind")
    cmd.add_argument("id")
    cmd.add_argument("version")
    cmd.add_argument("--expected", required=True)
    cmd.add_argument("--target", required=True)
    cmd.add_argument("--digest", required=True)
    cmd.add_argument("--reason", required=True)
    cmd = sub.add_parser("catalog")
    cmd.add_argument("--kind")
    cmd.add_argument("--status")
    cmd.add_argument("--after", type=int, default=0)
    cmd = sub.add_parser("instantiate")
    cmd.add_argument("request", type=Path)
    cmd.add_argument("--out", type=Path, required=True)
    cmd = sub.add_parser("engines")
    cmd.add_argument("--verify", action="store_true")
    cmd = sub.add_parser("schema")
    cmd.add_argument("--out", type=Path)
    cmd = sub.add_parser("compose", help="resolve model slots and append graph fragments, no deployment")
    cmd.add_argument("template", type=Path)
    cmd.add_argument("--with", dest="extensions", type=Path, action="append", default=[])
    cmd.add_argument("--bind", action="append", default=[], metavar="SLOT=MODEL_ID_OR_DIGEST")
    cmd.add_argument("--ref", action="append", default=[], metavar="SOURCE_ID=LOCAL_REF")
    cmd.add_argument("--name")
    cmd.add_argument("--out", type=Path, required=True)
    cmd = sub.add_parser(
        "fleet", help="Combine pinned single-camera graphs into one multi-camera deployment"
    )
    cmd.add_argument("name")
    cmd.add_argument("--camera", action="append", required=True, metavar="SOURCE_ID=GRAPH_PATH")
    cmd.add_argument("--live-slots", type=int, default=0)
    cmd.add_argument("--out", type=Path, required=True)
    cmd = sub.add_parser("compile")
    cmd.add_argument("graph", type=Path)
    cmd.add_argument("--revision", type=int, default=1)
    cmd.add_argument("--out", type=Path, required=True)
    for task in ("apply", "validate"):
        cmd = sub.add_parser(task)
        cmd.add_argument("graph", type=Path)
        cmd.add_argument("--expected", type=int, default=0)
        cmd.add_argument(
            "--in-place", action="store_true", help="Reject changes requiring a new pipeline"
        )
    for task in ("stop", "rollback", "status", "versions", "events", "instruments", "trace"):
        cmd = sub.add_parser(task)
        cmd.add_argument("name")
        if task in ("stop", "rollback"):
            cmd.add_argument("--expected", type=int, required=True)
        if task == "rollback":
            cmd.add_argument("--revision", type=int, required=True)
            cmd.add_argument("--in-place", action="store_true")
        if task in ("events", "trace"):
            cmd.add_argument("--after", type=int, default=0)
    for task in ("correlations", "discovery"):
        cmd = sub.add_parser(task)
        cmd.add_argument("--after", type=int, default=0)
    cmd = sub.add_parser("rollout-create", help="preflight versioned rollout against active graphs")
    cmd.add_argument("spec", type=Path)
    cmd = sub.add_parser("rollout-show")
    cmd.add_argument("name")
    cmd = sub.add_parser("rollout-step")
    cmd.add_argument("name")
    cmd.add_argument("action", choices=["advance", "rollback", "finalize"])
    cmd.add_argument("--expected", type=int, required=True)
    cmd.add_argument("--reason", required=True)
    cmd = sub.add_parser("provenance")
    cmd.add_argument("graph")
    cmd.add_argument("event")
    for task in ("capabilities", "graphs", "rollouts"):
        sub.add_parser(task)
    a = p.parse_args()
    home = a.home.resolve()
    name = identifier(a.credential)
    identifier(a.tenant)
    if a.command in (
        "install-plugin",
        "import-model",
        "register",
        "transition",
        "catalog",
        "instantiate",
    ):
        from .assets import Change, ModelAsset, Ref, adapter, instance_adapter
        from .catalog import Catalog, Resolution, install_plugin
        from .composition import instantiate

        cat = Catalog(home, a.tenant, not a.live)
        if a.command == "install-plugin":
            result = install_plugin(cat, read_mapping(a.manifest), a.library, a.sha256)
        elif a.command == "import-model":
            from .builder import BuildSpec, import_model

            result = import_model(cat, BuildSpec.model_validate(read_mapping(a.definition)), a.weights)
        elif a.command == "register":
            obj = adapter.validate_python(read_mapping(a.definition))
            result = cat.register(obj, local=isinstance(obj, ModelAsset))
        elif a.command == "transition":
            result = cat.change(
                a.kind,
                Ref(id=a.id, version=a.version),
                Change(expected=a.expected, target=a.target, digest=a.digest, reason=a.reason),
            )
        elif a.command == "instantiate":
            g = instantiate(
                Resolution(home, a.tenant, not a.live),
                instance_adapter.validate_python(read_mapping(a.request)),
            )
            _, digest = compile_graph(g, home, a.tenant, 1)
            atomic_file(a.out, canonical(g.model_dump()))
            result = {"graph": g.graph, "sha256_rev1": digest}
        else:
            result = cat.listing(a.kind, a.status, a.after)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif a.command == "init":
        from .journal import initialize

        initialize(home)
        print(issue(home, name, Principal(tenant=a.tenant, test=not a.live, role=a.role), a.rotate))
    elif a.command == "source":
        uri = a.file.resolve(strict=True).as_uri() if a.file else sys.stdin.readline().rstrip("\r\n")
        register_source(home, a.tenant, a.ref, uri, not a.live, a.replace)
        print(a.ref)
    elif a.command == "import-approval":
        from .release import import_receipt

        check(a.live, "approval import is an explicit --live operation")
        item = import_receipt(home, a.tenant, a.receipt.read_bytes(), a.report)
        print(item.kind, item.digest)
    elif a.command == "digests":
        from .compiler import graph_digests

        spec = load_graph(a.graph)
        check(spec.test != a.live, "wrong namespace")
        print(json.dumps(graph_digests(spec, home, a.tenant), indent=2))
    elif a.command == "engines":
        for file in sorted((home / "artifacts").glob("*/manifest.json")):
            digest = file.parent.name
            item = load_engine(home, digest, a.verify)
            print(item.id, item.version, item.family, item.precision, item.batch, digest)
    elif a.command == "schema":
        data = json.dumps(Graph.model_json_schema(), indent=2, ensure_ascii=False)
        if a.out:
            atomic_file(a.out, (data + "\n").encode(), 0o644)
        else:
            print(data)
    elif a.command in ("compose", "fleet"):
        if a.command == "fleet":
            spec = fleet(
                a.name, {k: load_graph(Path(v)) for k, v in pairs(a.camera).items()}, a.live_slots
            )
        else:
            spec = compose(home, a.template, a.extensions, a.bind, a.ref, a.name)
        check(spec.test != a.live, "wrong namespace")
        data, d = compile_graph(spec, home, a.tenant, 1)
        atomic_file(a.out, canonical(spec.model_dump()))
        print(
            json.dumps(
                {
                    "graph": spec.graph,
                    "sha256_rev1": d,
                    "bindings": [b.id for b in spec.bindings],
                    "models": {m.id: m.artifact for m in spec.models},
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif a.command == "compile":
        spec = load_graph(a.graph)
        check(spec.test != a.live, "wrong namespace")
        data, d = compile_graph(spec, home, a.tenant, a.revision)
        atomic_file(a.out, data)
        print(d)
    else:
        token = (home / "access" / (name + ".token")).read_text().strip()
        path = "/v4/graphs"
        payload = None
        if a.command in ("apply", "validate"):
            payload = {
                "graph": load_graph(a.graph).model_dump(),
                "expected": a.expected,
                "require_in_place": a.in_place,
            }
            if a.command == "validate":
                path = "/v4/validate"
        elif a.command in ("capabilities", "rollouts"):
            path = "/v4/" + a.command
        elif a.command in ("discovery", "correlations"):
            path = f"/v4/{a.command}?after={a.after}"
        elif a.command == "rollout-create":
            from .rollout import Rollout

            payload = Rollout.model_validate(read_mapping(a.spec)).model_dump()
            path = "/v4/rollouts"
        elif a.command in ("rollout-show", "rollout-step"):
            path = "/v4/rollouts/" + identifier(a.name)
            if a.command == "rollout-step":
                path += "/steps"
                payload = {"expected": a.expected, "action": a.action, "reason": a.reason}
        elif a.command == "provenance":
            from pydantic import TypeAdapter

            from .common import Digest

            path = f"/v4/graphs/{identifier(a.graph)}/events/{TypeAdapter(Digest).validate_python(a.event)}/provenance"
        elif a.command != "graphs":
            path += "/" + quote(identifier(a.name))
            if a.command != "status":
                path += "/" + a.command
            if a.command in ("stop", "rollback"):
                payload = {"expected": a.expected}
                if a.command == "rollback":
                    payload["revision"] = a.revision
                    payload["require_in_place"] = a.in_place
            if a.command in ("events", "trace"):
                path += "?after=" + str(a.after)
        url = "http://127.0.0.1:" + str(int(os.environ.get("AIS_PORT", "18942"))) + path
        headers = {"Authorization": "Bearer " + token}
        with httpx.Client(
            timeout=600 if a.command in ("rollout-create", "rollout-step") else 60, trust_env=False
        ) as client:
            res = (
                client.post(
                    url,
                    content=canonical(payload),
                    headers={**headers, "Content-Type": "application/json"},
                )
                if payload
                else client.get(url, headers=headers)
            )
        print(json.dumps(res.json(), ensure_ascii=False, indent=2))
        if not res.is_success:
            raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError, httpx.HTTPError) as exc:
        print(str(exc)[:420], file=sys.stderr)
        raise SystemExit(2) from None
