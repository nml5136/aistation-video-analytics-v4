"""Offline graph composition. Only a pinned, standalone Graph reaches the control API."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from .assets import FleetInstance, Instance
from .common import canonical, check, identifier, sha
from .models import load_engine
from .schema import Graph


class UniqueKeys(yaml.SafeLoader):
    """Reject duplicate keys instead of silently overriding a safety threshold."""

    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        keys = [self.construct_object(k, deep=deep) for k, _ in node.value]
        check(all(isinstance(k, str) for k in keys), "graph keys must be strings")
        check(len(keys) == len(set(keys)), "duplicate graph key")
        return super().construct_mapping(node, deep)


# Treat "off" and "on" as tracker names, not YAML 1.1 truth values.
UniqueKeys.yaml_implicit_resolvers = {
    ch: [item for item in rules if item[0] != "tag:yaml.org,2002:bool"]
    for ch, rules in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
UniqueKeys.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|false)$", re.IGNORECASE), list("tTfF")
)


def json_pairs(items):
    check(len(dict(items)) == len(items), "duplicate graph key")
    return dict(items)


def read_mapping(path: Path):
    check(path.stat().st_size <= 2 * 1024 * 1024, "input too large")
    try:
        text = path.read_text()
        if path.suffix.lower() == ".json":
            raw = json.loads(text, object_pairs_hook=json_pairs)
        else:
            raw = yaml.load(text, Loader=UniqueKeys)
    except yaml.YAMLError as e:
        raise ValueError("invalid graph syntax") from e
    check(isinstance(raw, dict), "expected a mapping")
    return raw


def pairs(items: list[str]):
    result = {}
    for arg in items:
        key, sep, value = arg.partition("=")
        check(sep and value and identifier(key) not in result, "expected unique id=value")
        result[key] = value
    return result


def resolve(home: Path, selector: str):
    if re.fullmatch("[0-9a-f]{64}", selector):
        load_engine(home, selector)
        return selector
    identifier(selector)
    found = []
    for file in sorted((home / "artifacts").glob("*/manifest.json")):
        digest = file.parent.name
        item = load_engine(home, digest, verify=False)
        if item.id == selector:
            found.append(digest)
    check(
        len(found) == 1,
        f"expected exactly one engine for {selector}, found {len(found)}. Use a full digest.",
    )
    load_engine(home, found[0])
    return found[0]


def compose(
    home: Path,
    template: Path,
    extensions: list[Path],
    bindings: list[str],
    sources: list[str],
    name: str | None = None,
) -> Graph:
    raw = read_mapping(template)
    if name is not None:
        raw["graph"] = identifier(name)
    for file in extensions:
        fragment = read_mapping(file)
        check(
            set(fragment) <= {"models", "nodes", "bindings", "points"},
            "extension can only append graph components",
        )
        for section, items in fragment.items():
            check(isinstance(items, list) and isinstance(raw.get(section, []), list), "expected a list")
            raw.setdefault(section, []).extend(items)
    options = pairs(bindings)
    used = {}
    for model in raw.get("models", []):
        check(
            isinstance(model, dict) and isinstance(model.get("artifact"), str),
            "artifact or slot required",
        )
        if model["artifact"].startswith("@"):
            slot = identifier(model["artifact"][1:])
            check(slot in options, "missing binding for " + slot)
            if slot not in used:
                used[slot] = resolve(home, options[slot])
            model["artifact"] = used[slot]
    check(used.keys() == options.keys(), "unused model binding")
    refs = pairs(sources)
    for item in raw.get("sources", []):
        check(isinstance(item, dict), "source object required")
        if item.get("id") in refs:
            item["ref"] = identifier(refs.pop(item["id"]))
    check(not refs, "unknown camera ID")
    return Graph.model_validate(raw)


def _append_bindings(g: Graph, camera: str, nodes: dict, bindings: list):
    source = g.sources[0]
    local_points = {p.id for p in g.points}
    local_models = {m.id for m in g.models}
    lookup = {n.id: n for n in g.nodes}
    resolved = {}

    def visit(key, ancestors):
        check(key in lookup and key not in ancestors, "unknown or cyclic local dependency")
        if key in resolved:
            return resolved[key]
        n = lookup[key]
        item = n.model_dump()
        for k in ("model", "pose"):
            check(not item.get(k) or item[k] in local_models, "unknown camera model")
        check("point" not in item or item["point"] in local_points, "unknown camera point")
        item["deps"] = [visit(d, ancestors | {key}) for d in n.deps]
        if n.op == "behavior":
            item["inputs"] = {p: visit(v, ancestors | {key}) for p, v in n.inputs.items()}
        stable = key[:45] + "." + sha(canonical(item))[:16]
        item["id"] = stable
        check(nodes.setdefault(stable, item) == item, "conflicting node identity")
        resolved[key] = stable
        return stable

    for binding in g.bindings:
        check(binding.source == source.id, "binding source mismatch")
        key = identifier(camera + "." + binding.id)
        bindings.append(
            binding.model_dump() | {"id": key, "root": visit(binding.root, set()), "source": camera}
        )
    check(len(resolved) == len(lookup), "unreferenced camera node")


def fleet(name: str, cameras: dict[str, Graph], live_slots: int = 0) -> Graph:
    """Compose independently calibrated cameras without duplicating shared model placements.

    A node ID includes its input subgraph. Adding any camera, even one sorting first,
    cannot rename an existing binding's dependencies. Stateful rule memory is per binding.
    """
    check(1 <= len(cameras) <= 64, "expected 1 to 64 cameras")
    first = next(iter(cameras.values()))
    shared = first.pipeline.model_dump(exclude={"tracker", "live_slots"})
    trackers = set()
    sources = []
    placements = {}
    points = {}
    nodes = {}
    bindings = []
    instance = None
    if any(g.instance for g in cameras.values()):
        check(
            all(isinstance(g.instance, Instance) for g in cameras.values()),
            "fleet requires all single template instances or all standalone graphs",
        )
        instance = FleetInstance(
            graph=name, cameras={key: g.instance for key, g in cameras.items()}, live_slots=live_slots
        )
    for camera, g in sorted(cameras.items()):
        identifier(camera)
        check(len(g.sources) == 1, "each camera needs one source")
        (source,) = g.sources
        check((g.gpu, g.test) == (first.gpu, first.test), "different GPU or namespace")
        check(
            shared == g.pipeline.model_dump(exclude={"tracker", "live_slots"}),
            "inconsistent pipeline options",
        )
        check(g.pipeline.live_slots in (0, live_slots), "inconsistent live_slots")
        if g.pipeline.tracker != "off":
            trackers.add(g.pipeline.tracker)
        sources.append(source.model_dump() | {"id": camera})
        local_models = {m.id for m in g.models}
        for model in g.models:
            check(
                placements.setdefault(model.id, model) == model, "model placement conflict: " + model.id
            )
        for point in g.points:
            check(
                point.source == source.id and point.id not in points,
                "point IDs must be unique across cameras",
            )
            check(g.test or camera == source.id, "keep the approved point source ID")
            check(not point.locator or point.locator in local_models, "unknown point locator")
            check(
                not point.digital or not point.digital.ocr or point.digital.ocr in local_models,
                "unknown OCR",
            )
            points[point.id] = point.model_dump() | {"source": camera}
        _append_bindings(g, camera, nodes, bindings)
    check(len(trackers) <= 1, "use one tracker for all primary detections")
    order = sorted(placements.values(), key=lambda m: (m.mode != "primary", m.id))
    return Graph(
        graph=identifier(name),
        instance=instance,
        test=first.test,
        gpu=first.gpu,
        sources=sources,
        pipeline=shared | {"tracker": next(iter(trackers), "off"), "live_slots": live_slots},
        models=order,
        points=list(points.values()),
        nodes=list(nodes.values()),
        bindings=bindings,
    )
