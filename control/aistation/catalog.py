"""Append-only versions and guarded state changes for locally trusted algorithm packages."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from pathlib import Path

from .assets import Behavior, Change, ModelAsset, Plugin, Ref, ReviewPolicy, Template, adapter, freeze
from .common import atomic_file, canonical, check, confined, hash_file, identifier, now_ms, sha
from .journal import ROOT, database
from .models import load_engine
from .release import receipt

CHANGES = {
    "DRAFT": {"VALIDATED", "RETIRED"},
    "VALIDATED": {"RELEASED", "RETIRED"},
    "RELEASED": {"DISABLED", "RETIRED"},
    "DISABLED": {"RELEASED", "RETIRED"},
    "RETIRED": set(),
}
NAMESPACE = "tenant=? AND test=?"
ENTRY = NAMESPACE + " AND kind=? AND id=? AND version=?"


def init_catalog(home):
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    with database(home / "control.db") as db:
        db.executescript((ROOT / "contracts/control.sql").read_text())
        db.executescript((ROOT / "contracts/catalog.sql").read_text())


def plugin_directory(home, tenant, test):
    return home / "extensions" / identifier(tenant) / ("test" if test else "live")


def probe_plugin(plugin: Plugin, file: Path):
    check(
        0 < file.stat().st_size <= 64 * 1024 * 1024 and hash_file(file) == plugin.binary_sha,
        "extension executable digest mismatch",
    )
    worker = Path(os.environ.get("AIS_BUILD", ROOT / "build")) / "ais-extension"
    try:
        run = subprocess.run(
            [worker, "--probe", file.resolve()],
            env={"LD_LIBRARY_PATH": os.getenv("LD_LIBRARY_PATH", "")},
            timeout=5,
            capture_output=True,
            check=False,
        )
        check(run.returncode == 0 and len(run.stdout) <= 4097, "extension probe failed")
        expected = plugin.model_dump(include={"abi", "id", "version", "input", "output"})
        check(json.loads(run.stdout) == expected, "extension ABI or port mismatch")
    except subprocess.TimeoutExpired as exc:
        raise ValueError("extension probe timed out") from exc


def install_plugin(catalog, definition, file, expected_sha):
    """Local CLI only. The caller has independently reviewed this digest and the native binary."""
    file = file.resolve(strict=True)
    check(definition.get("binary_sha", expected_sha) == expected_sha, "extension pin mismatch")
    item = Plugin.model_validate({**definition, "binary_sha": expected_sha})
    data = freeze(item)
    directory = plugin_directory(catalog.home, *catalog.scope) / sha(data)
    check(0 < file.stat().st_size <= 64 * 1024 * 1024, "invalid extension size")
    binary = file.read_bytes()
    check(sha(binary) == expected_sha, "extension executable digest mismatch")
    atomic_file(directory / "plugin.so", binary)
    atomic_file(directory / "manifest.json", data)
    return catalog.register(item, local=True)


def verify_model(home, item: ModelAsset, *, verify=True):
    identity = None
    for digest in item.variants.values():
        e = load_engine(home, digest, verify)
        check(e.id == item.id and e.version == item.version, "model identity does not match executable")
        check(e.trt == "10.16.0" and e.sm > 0 and e.gpu, "unsupported engine runtime")
        current = (e.source_sha, e.family, e.labels, e.license_ref)
        check(identity in (None, current), "variants must share weights, taxonomy and license")
        identity = current
        check(item.labels.keys() <= set(e.labels), "unknown model alias")
        check(not item.labels or e.family not in ("ctc", "simcc"), "fixed vocabulary cannot be remapped")
        e.model_copy(update={"labels": [item.labels.get(x, x) for x in e.labels]}).labels_valid()
    check(len(set(item.variants.values())) == len(item.variants), "duplicate engine variant")


def dependencies(item):
    """Fixed references form a DAG of already released catalog entries. Models are instance slots."""
    if isinstance(item, ModelAsset) and item.dataset:
        yield "dataset", item.dataset
    if isinstance(item, ReviewPolicy):
        yield "prompt", item.prompt
        yield "vlm", item.vlm
    if isinstance(item, (Behavior, Template)):
        nodes = item.nodes if isinstance(item, Behavior) else item.graph["nodes"]
        for node in nodes:
            if node.get("op") == "behavior":
                yield "behavior", Ref.model_validate(node.get("behavior"))
            if node.get("op") == "extension":
                call = node.get("call")
                check(isinstance(call, dict), "missing native call")
                yield "plugin", Ref.model_validate(call.get("plugin"))
    if isinstance(item, Template):
        for pt in item.graph.get("points", []):
            if pt.get("kind") == "extension":
                call = pt.get("extension")
                check(isinstance(call, dict), "missing point plugin")
                yield "plugin", Ref.model_validate(call.get("plugin"))
        for binding in item.graph["bindings"]:
            if binding.get("review_policy"):
                yield "review", Ref.model_validate(binding["review_policy"])


def pin(row):
    return {k: row[k] for k in ("kind", "id", "version", "digest")}


def exposed(row):
    check(sha(row["definition"]) == row["digest"], "catalog content drift")
    return {
        **pin(row),
        "status": row["status"],
        "updated_ms": row["updated_ms"],
        "definition": json.loads(row["definition"]),
    }


class Catalog:
    def __init__(self, home: Path, tenant: str, test: bool, *, create=True):
        self.home = home
        self.path = home / "control.db"
        self.scope = identifier(tenant), int(test)
        if create:
            init_catalog(home)

    def key(self, kind, ref):
        return *self.scope, identifier(kind), identifier(ref.id), identifier(ref.version)

    def find(self, kind, ref, db):
        row = db.execute("SELECT * FROM assets WHERE " + ENTRY, self.key(kind, ref)).fetchone()
        if not row:
            raise FileNotFoundError("catalog entry unavailable")
        return row

    def get(self, kind, ref):
        with database(self.path) as db:
            return exposed(self.find(kind, ref, db))

    def listing(self, kind=None, status=None, after=0, limit=100):
        check(0 <= after and 1 <= limit <= 500, "invalid catalog cursor")
        with database(self.path) as db:
            rows = db.execute(
                "SELECT rowid,* FROM assets WHERE "
                + NAMESPACE
                + " AND (? IS NULL OR kind=?) AND (? IS NULL OR status=?) AND rowid>? ORDER BY rowid LIMIT ?",
                (*self.scope, kind, kind, status, status, after, limit),
            ).fetchall()
            return {"items": [exposed(r) for r in rows], "next": rows[-1]["rowid"] if rows else after}

    def validate(self, item):
        if isinstance(item, Plugin):
            data = freeze(item)
            base = confined(plugin_directory(self.home, *self.scope), sha(data))
            check(confined(base, "manifest.json").read_bytes() == data, "extension manifest drift")
            probe_plugin(item, confined(base, "plugin.so"))
        if isinstance(item, ModelAsset):
            verify_model(self.home, item)
            if item.build_sha:
                from .builder import verify_archive

                verify_archive(self, item)
        if isinstance(item, (Behavior, Template)):
            from .composition import validate_definition

            validate_definition(item)
        for kind, ref in dependencies(item):
            self.require(kind, ref)

    def _link(self, db, item, digest):
        for category, ref in dependencies(item):
            other = self.find(category, ref, db)
            check(other["status"] == "RELEASED", "catalog dependency not released")
            db.execute(
                "INSERT OR IGNORE INTO asset_links VALUES(?,?,?,?)",
                (*self.scope, digest, other["digest"]),
            )

    def register(self, item, *, local=False):
        item = adapter.validate_python(item.model_dump())
        check(local or not isinstance(item, Plugin), "install binary plugins with the local CLI")
        data = freeze(item)
        digest = sha(data)
        self.validate(item)
        key = self.key(item.kind, item)
        with database(self.path, write=True) as db:
            old = db.execute("SELECT * FROM assets WHERE " + ENTRY, key).fetchone()
            if old:
                check(old["digest"] == digest, "asset version is immutable")
                return exposed(old)
            now = now_ms()
            db.execute("INSERT INTO assets VALUES(?,?,?,?,?,?,?,'DRAFT',?)", (*key, digest, data, now))
            self._link(db, item, digest)
            if isinstance(item, ModelAsset):
                check(
                    not any(
                        "rollout" in use for use in self._usage(db, self.find(item.kind, item, db), True)
                    ),
                    "cannot adopt engine during rollback window",
                )
                for d in item.variants.values():
                    if not local:
                        check(
                            not db.execute(
                                "SELECT 1 FROM engine_bindings WHERE artifact=? AND (tenant<>? OR test<>?)",
                                (d, *self.scope),
                            ).fetchone(),
                            "cross-namespace engine import requires local registration",
                        )
                    try:
                        db.execute(
                            "INSERT INTO engine_bindings VALUES(?,?,?,?)", (*self.scope, d, digest)
                        )
                    except sqlite3.IntegrityError as exc:
                        raise ValueError("engine already belongs to a model") from exc
            db.execute(
                "INSERT INTO asset_history(tenant,test,digest,old,new,reason,at_ms) VALUES(?,?,?,NULL,'DRAFT','registered',?)",
                (*self.scope, digest, now),
            )
            return exposed(self.find(item.kind, item, db))

    def _usage(self, db, row, active_only):
        query = """SELECT d.graph,d.revision,d.plan,d.status,w.target,w.revision current FROM deployments d
            LEFT JOIN desired w USING(tenant,test,graph) WHERE d.tenant=? AND d.test=?"""
        if active_only:
            query += " AND (d.status='PREPARED' OR (d.revision=w.revision AND w.target='RUNNING'))"
        matches = []
        raw = set(json.loads(row["definition"]).get("variants", {}).values())
        for record in db.execute(query + " ORDER BY d.created_ms DESC", self.scope):
            plan = json.loads(record["plan"])
            if any(a["digest"] == row["digest"] for a in plan.get("assets", [])) or any(
                m["artifact"] in raw for m in plan["models"]
            ):
                matches.append(
                    {
                        "graph": record["graph"],
                        "revision": record["revision"],
                        "status": record["status"],
                        "current": record["revision"] == record["current"],
                        "target": record["target"],
                    }
                )
        for item in db.execute(
            "SELECT id,state,body FROM rollouts WHERE tenant=? AND test=? AND state NOT IN ('ROLLED_BACK','FINALIZED')",
            self.scope,
        ):
            pins = json.loads(item["body"]).get("reserved", {})
            if any(a["digest"] == row["digest"] for a in pins.get("assets", [])) or any(
                m["artifact"] in raw for m in pins.get("models", [])
            ):
                matches.append({"rollout": item["id"], "state": item["state"]})
        for parent in db.execute(
            """SELECT a.kind,a.id,a.version,a.status FROM asset_links l
                JOIN assets a ON l.tenant=a.tenant AND l.test=a.test AND l.owner=a.digest
                WHERE l.tenant=? AND l.test=? AND l.dependency=?""",
            (*self.scope, row["digest"]),
        ):
            if not active_only or parent["status"] == "RELEASED":
                matches.append({"dependent": dict(parent)})
        return matches

    def details(self, kind, ref):
        with database(self.path) as db:
            row = self.find(kind, ref, db)
            audit = db.execute(
                "SELECT seq,old,new,reason,at_ms FROM asset_history WHERE "
                + NAMESPACE
                + " AND digest=? ORDER BY seq",
                (*self.scope, row["digest"]),
            )
            result = exposed(row) | {
                "usage": self._usage(db, row, False),
                "dependencies": [
                    dict(v)
                    for v in db.execute(
                        """SELECT a.kind,a.id,a.version,a.status,a.digest
                    FROM asset_links l JOIN assets a ON l.tenant=a.tenant AND l.test=a.test AND l.dependency=a.digest
                    WHERE l.tenant=? AND l.test=? AND l.owner=? ORDER BY a.kind,a.id,a.version""",
                        (*self.scope, row["digest"]),
                    )
                ],
                "history": [dict(a) for a in audit],
            }
            if kind == "model":
                result["engines"] = {
                    name: load_engine(self.home, d, False).model_dump()
                    for name, d in result["definition"]["variants"].items()
                }
            return result

    def change(self, kind, ref, cmd: Change):
        row = self.get(kind, ref)
        check(row["digest"] == cmd.digest and row["status"] == cmd.expected, "stale asset revision")
        check(cmd.target in CHANGES[cmd.expected], "invalid asset transition")
        item = adapter.validate_python(row["definition"])
        if cmd.target in ("VALIDATED", "RELEASED"):
            self.validate(item)
        if cmd.target == "RELEASED" and not self.scope[1]:
            receipt(self.home, self.scope[0], "assets", cmd.digest)
            if isinstance(item, ModelAsset):
                for d in item.variants.values():
                    receipt(self.home, self.scope[0], "models", d)
        with database(self.path, write=True) as db:
            current = self.find(kind, ref, db)
            check(
                current["status"] == cmd.expected and current["digest"] == cmd.digest,
                "stale asset revision",
            )
            if cmd.target in ("VALIDATED", "RELEASED"):
                self._link(db, item, cmd.digest)
            if cmd.target in ("RETIRED", "DISABLED"):
                check(
                    not self._usage(db, current, True),
                    "asset referenced by running or pending deployment, rollback window or released catalog entry",
                )
            if kind == "correlation" and cmd.target == "RELEASED":
                from .correlation import activate

                activate(self.home, db, self.scope, current, item)
            now = now_ms()
            db.execute(
                "UPDATE assets SET status=?,updated_ms=? WHERE " + ENTRY,
                (cmd.target, now, *self.key(kind, ref)),
            )
            db.execute(
                "INSERT INTO asset_history(tenant,test,digest,old,new,reason,at_ms) VALUES(?,?,?,?,?,?,?)",
                (*self.scope, cmd.digest, cmd.expected, cmd.target, cmd.reason, now),
            )
            return exposed(self.find(kind, ref, db))

    def require(self, kind, ref):
        asset = self.get(kind, ref)
        check(asset["status"] == "RELEASED", f"{kind} version not released")
        if not self.scope[1]:
            receipt(self.home, self.scope[0], "assets", asset["digest"])
        return adapter.validate_python(asset["definition"])


class Resolution:
    """Resolve once during compilation. No 'latest' selection, no lookup on the frame path."""

    def __init__(self, home, tenant, test):
        self.catalog = Catalog(home, tenant, test, create=False)
        self.pins = {}
        self.extensions = {}
        self.cache = {}

    def asset(self, kind, ref):
        key = (kind, ref.id, ref.version)
        if key not in self.cache:
            if not self.catalog.path.exists():
                raise FileNotFoundError("catalog is empty")
            item = self.catalog.require(kind, ref)
            digest = sha(freeze(item))
            self.pins[key] = {"kind": kind, "id": item.id, "version": item.version, "digest": digest}
            self.cache[key] = item
        return self.cache[key]

    def plugin(self, call, output):
        item = self.asset("plugin", call.plugin)
        check(item.output == output, "extension result type mismatch")
        digest = sha(freeze(item))
        if digest not in self.extensions:
            self.catalog.validate(item)
            self.extensions[digest] = item.model_dump()
        return {"digest": digest, "params": item.bind(call.params)}

    def model(self, provider):
        item = self.asset("model", provider)
        check(
            item.capabilities.get(provider.capability) == provider.contract,
            "incompatible model capability",
        )
        check(provider.variant in item.variants, "missing hardware variant")
        if item.dataset:
            self.asset("dataset", item.dataset)
        return item.variants[provider.variant], item.labels


def validate_pins(db, tenant, test, plan):
    """Repeat the state check in the PREPARED transaction, serialized with disable/retire."""
    scope = (tenant, int(test))
    for item in plan.get("assets", []):
        row = db.execute(
            "SELECT digest,status FROM assets WHERE " + ENTRY,
            (*scope, item["kind"], item["id"], item["version"]),
        ).fetchone()
        check(
            row and row["digest"] == item["digest"] and row["status"] == "RELEASED",
            "asset changed during deployment",
        )
    for model in plan["models"]:
        row = db.execute(
            "SELECT a.status FROM assets a JOIN engine_bindings b USING(tenant,test,digest) WHERE a.tenant=? AND a.test=? AND b.artifact=?",
            (*scope, model["artifact"]),
        ).fetchone()
        if not row:
            check(not model.get("provider"), "missing engine binding")
            if not db.execute(
                "SELECT 1 FROM engine_bindings WHERE artifact=?", (model["artifact"],)
            ).fetchone():
                continue
            row = {"status": "OUT_OF_SCOPE"}
        if model.get("provider"):
            check(row["status"] == "RELEASED", "engine belongs to an unreleased model")
            continue
        # An active legacy digest may be adopted without breaking identical restart.
        # New placements of managed engines must pin the typed provider and its dependencies.
        if row["status"] in ("DRAFT", "VALIDATED", "RELEASED", "OUT_OF_SCOPE") and "key" in plan:
            existing = db.execute(
                """SELECT 1 FROM desired JOIN deployments USING(tenant,test,graph,revision)
                    WHERE tenant=? AND test=? AND graph=? AND target='RUNNING' AND status='ACCEPTED' AND digest=?""",
                (*scope, plan["key"]["graph"], sha(canonical(plan))),
            ).fetchone()
            if existing:
                continue
        check(row["status"] != "OUT_OF_SCOPE", "engine unavailable in this namespace")
        check(row["status"] == "RELEASED", "engine belongs to an unreleased model")
        raise ValueError("managed engine requires a provider binding")


def check_compiled(home, tenant, test, plan):
    path = home / "control.db"
    if plan["models"] and path.exists():
        with database(path) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='assets'").fetchone():
                validate_pins(db, tenant, test, plan)
