"""Graph compiler and admission checks. Source credentials never enter a deployment."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

from . import __version__
from .catalog import Resolution, check_compiled
from .common import atomic_file, canonical, check, confined, identifier, sha
from .composition import expand, instantiate
from .models import DETECTORS, load_engine
from .ports import arity
from .ports import placements as placement_modes
from .release import receipt
from .schema import Graph, check_polygon


def source_file(home: Path, tenant: str, ref: str):
    return home / "sources" / identifier(tenant) / (identifier(ref) + ".json")


def register_source(home: Path, tenant: str, ref: str, uri: str, test: bool, replace: bool = False):
    """Local operator action only. The network API accepts references, never arbitrary URLs."""
    check(len(uri) <= 8192 and not any(ord(c) < 32 for c in uri), "invalid source URI")
    parsed = urlsplit(uri)
    check(parsed.scheme in ("file", "rtsp", "rtsps"), "use local file or RTSP(S)")
    if parsed.scheme == "file":
        check(not parsed.netloc and not parsed.query and not parsed.fragment, "invalid local URI")
        path = Path(unquote(parsed.path)).resolve(strict=True)
        check(path.is_file(), "not a media file")
        uri = path.as_uri()
    else:
        check(bool(parsed.hostname) and not parsed.fragment, "invalid RTSP endpoint")
    path = source_file(home, tenant, ref)
    check(replace or not path.exists(), "source already registered")
    atomic_file(path, canonical({"uri": uri, "test": test}))


def _infer(node, types, models, points, placements):
    """Reject bad joins or untracked subjects before they reach the camera."""
    op = node.op
    low, high = arity(op)
    check(low <= len(node.deps) <= high, f"{node.id}: wrong input count")
    check(len(set(node.deps)) == len(node.deps), f"{node.id}: duplicate input")
    deps = [types[d] for d in node.deps]
    if hasattr(node, "zone"):
        check_polygon(node.zone)
        for z in getattr(node, "exclude", []):
            check_polygon(z)
    if hasattr(node, "line"):
        check(node.line[0] != node.line[1], "zero length line")
    if getattr(node, "pose", None):
        check(
            node.pose in models
            and models[node.pose].family == "simcc"
            and placements[node.pose].mode == "object"
            and placements[node.pose].selector.labels == ["person"],
            "pose model required",
        )
    if hasattr(node, "model"):
        check(node.model in models, f"{node.id}: missing model")
        m = models[node.model]
        placement = placements[node.model].mode
        if op == "roi":
            check(placement == "object" and deps[0].startswith("track:"), "ROI requires tracked objects")
            check(m.family in DETECTORS or m.family in ("ctc", "imagenet"), "unsupported ROI result")
            if m.family == "ctc":
                check(node.label is None, "text ROI cannot use class")
            else:
                check(node.text is None and node.label in m.labels, "ROI requires valid class")
            check(node.score >= m.threshold, "ROI score below model floor")
            return deps[0]
        if op == "attribute":
            check(m.family == "imagenet" and placement == "object", "object classifier required")
        else:
            check(m.family in DETECTORS, "detector required")
        if hasattr(node, "score"):
            check(node.score >= m.threshold, f"{node.id}: requested score below model floor")
        if op == "gesture":
            normalized = node.label.lower().replace(" ", "_")
            permitted = {
                "smoking": {"cigarette", "tobacco", "cigar", "烟支"},
                "phone": {"phone", "cell_phone", "mobile_phone", "手机"},
            }
            check(normalized in permitted[node.action], "gesture requires an explicit hand object")
        if op == "associate":
            check(
                node.positive in m.labels
                and node.negative in m.labels
                and node.positive != node.negative,
                "PPE class mismatch",
            )
        if hasattr(node, "label"):
            check(node.label in m.labels, "unknown model label")
    if op == "extension":
        check(deps[0] == "scene" or deps[0].startswith("track:"), "extension expects track or scene")
        return deps[0]
    if op == "objects":
        check(set(node.labels) <= set(m.labels), "unknown object label")
        check(placement in ("primary", "frame"), "objects require a full-frame detector")
        return "track:" + node.model if placement == "primary" else "boxes:" + node.model
    if op in {"reading", "device"}:
        check(node.point in points, "point not found")
        check(
            (bool(points[node.point].device) or points[node.point].output == "state")
            == (op == "device"),
            "point kind does not match node",
        )
        return op
    if op in {"quality", "heartbeat", "inspect"}:
        return op
    if op in ("compare", "state_is"):
        check(deps == (["reading"] if op == "compare" else ["device"]), "mismatched point input")
        return "scene"
    if op == "gate":
        check(
            deps[0].startswith(("track:", "cluster:")) and all(t == "scene" for t in deps[1:]),
            "gate requires subjects then scene predicates",
        )
        return deps[0]
    check(
        all(
            v not in {"reading", "device", "heartbeat", "quality", "inspect", "sequence", "pulse"}
            for v in deps
        ),
        "terminal node wired upstream",
    )
    if op in ("all", "any", "conflict"):
        check(
            len(set(deps)) == 1 and not deps[0].startswith("boxes:"),
            "join requires same identity domain",
        )
        return deps[0]
    if op == "sequence":
        check(all(d == "scene" for d in deps), "steps require scene predicates (use count)")
        check(node.timeout_ms > 0, "invalid sequence timeout")
        check(
            not node.departure_step or len(deps) >= 3, "departure needs arrival and an intermediate step"
        )
        return "sequence"
    if op == "clusters":
        check(deps[0].startswith(("boxes:", "track:")), "cluster object detections only")
        return "cluster:" + node.id
    if op in ("count", "occupancy"):
        check(deps[0].startswith(("track:", "cluster:", "boxes:")), "count requires objects")
        if op == "count":
            check(node.at_least <= node.at_most, "count bounds")
        return "scene"
    if op == "not":
        check(deps[0] == "scene", "negation requires an observed scene")
    if op == "inside":
        check(deps[0].startswith(("track:", "cluster:", "boxes:")), "inside requires boxes")
    if op in ("cross", "direction", "stationary", "associate", "attribute", "gesture", "fall", "climb"):
        check(deps[0].startswith("track:"), "tracked primary target required")
    if op == "cross":
        check(node.rearm >= node.band, "rearm inside dead band")
    if op == "hold":
        check(not deps[0].startswith("boxes:"), "hold requires stable identities")
    return "pulse" if op in ("cross", "climb") else deps[0]


def topological(graph: Graph, models, points, placements):
    nodes = {n.id: n for n in graph.nodes}
    ordered = []
    types = {}
    costs = {}
    depths = {}

    def visit(i, stack):
        check(i not in stack, "cycle in " + i)
        check(i in nodes, "missing dependency " + i)
        if i in types:
            return
        n = nodes[i]
        for d in n.deps:
            visit(d, stack | {i})
        depths[i] = 1 + max((depths[d] for d in n.deps), default=0)
        costs[i] = 1 + sum(costs[d] for d in n.deps)
        check(depths[i] <= 32 and costs[i] <= 512, "expanded evidence budget exceeded")
        types[i] = _infer(n, types, models, points, placements)
        if n.op == "compare":
            check(points[nodes[n.deps[0]].point].unit == n.unit, "measurement unit mismatch")
        if n.op == "sequence":
            step_nodes = [nodes[dep] for dep in n.deps]
            check(
                all(x.op == "count" and types[x.deps[0]].startswith("track:") for x in step_nodes),
                "sequence needs tracked counts",
            )
            check(
                all(x.at_least > 0 for x in (step_nodes[:-1] if n.departure_step else step_nodes)),
                "empty steps allowed only on explicit departure",
            )
            if n.departure_step:
                last = step_nodes[-1]
                check(
                    last.at_least == last.at_most == 0 and last.deps == step_nodes[0].deps,
                    "departure must use same arrival zone",
                )
        ordered.append(n)

    for b in graph.bindings:
        visit(b.root, set())
    check(len(ordered) == len(nodes), "unreachable nodes")
    return ordered, types


def resolve_graph(graph, resolution):
    if graph.instance:
        check(
            canonical(instantiate(resolution, graph.instance).model_dump())
            == canonical(graph.model_dump()),
            "template instance was edited outside its parameters",
        )
    return expand(resolution, graph)


def graph_digests(graph: Graph, home: Path, tenant: str):
    """Inventory before point approval, without reading camera credentials or loading native code."""
    resolution = Resolution(home, tenant, graph.test)
    graph, _ = resolve_graph(graph, resolution)
    models = {
        m.id: (resolution.model(m.provider)[0] if m.provider else m.artifact) for m in graph.models
    }
    for n in graph.nodes:
        if n.op == "extension":
            resolution.asset("plugin", n.call.plugin)
    for pt in graph.points:
        if pt.extension:
            resolution.asset("plugin", pt.extension.plugin)
    for binding in graph.bindings:
        if binding.review_policy:
            policy = resolution.asset("review", binding.review_policy)
            resolution.asset("prompt", policy.prompt)
            resolution.asset("vlm", policy.vlm)
    return {
        "models": models,
        "assets": [resolution.pins[k] for k in sorted(resolution.pins)],
        "points": {pt.id: sha(canonical(pt.model_dump())) for pt in graph.points},
    }


def compile_graph(graph: Graph, home: Path, tenant: str, revision: int, *, verify: bool = True):
    identifier(tenant)
    # Python callers can edit a typed graph in place after initial parsing.
    # Validate a fresh snapshot including nested bindings before any RPC.
    graph = Graph.model_validate(graph.model_dump())
    check(1 <= revision < 2**63, "invalid revision")
    resolution = Resolution(home, tenant, graph.test)
    graph, contracts = resolve_graph(graph, resolution)
    aliases = {}
    for model in graph.models:
        if model.provider:
            model.artifact, aliases[model.id] = resolution.model(model.provider)
    sources = {s.id: s for s in graph.sources}
    placements = {m.id: m for m in graph.models}
    placements_seen = set()
    for m in graph.models:
        view = "scene" if m.mode in ("primary", "frame") else m.mode
        if m.selector:
            view += sha(canonical(m.selector.model_dump()))
        check(
            (m.artifact, view) not in placements_seen,
            "shared model must use one placement and multiple references",
        )
        placements_seen.add((m.artifact, view))
    points = {p.id: p for p in graph.points}
    models = {k: load_engine(home, m.artifact, verify) for k, m in placements.items()}
    originals = dict(models)
    for key, mapping in aliases.items():
        if mapping:
            models[key] = models[key].model_copy(
                update={"labels": [mapping.get(x, x) for x in models[key].labels]}
            )
            models[key].labels_valid()
    poses = sum(1 for m in models.values() if m.family == "simcc")
    check(poses <= 1, "one pose identity domain per tracker")
    primary = [m.id for m in graph.models if m.mode == "primary"]
    check(len(primary) <= 1, "one primary tracker domain per graph")
    check(not graph.models or not primary or graph.models[0].id == primary[0], "primary must come first")
    check(
        bool(primary) == (graph.pipeline.tracker != "off"),
        "use a tracked primary or explicitly disable tracking",
    )
    # Dependencies may be declared in any order. Order only the exported
    # execution plan; preserve independent stages' order and real concurrency.
    upstream = {}

    def parents(name, stack=()):
        check(name not in stack, "cyclic ROI dependency")
        check(len(stack) < 4, "ROI cascade exceeds four object stages")
        sel = placements[name].selector
        if not sel or not sel.via:
            return []
        via = sel.via
        check(
            via in models and placements[via].mode == "object" and models[via].family in DETECTORS,
            "ROI parent must be an object detector",
        )
        return [via, *parents(via, (*stack, name))]

    for k, m in models.items():
        upstream[k] = parents(k)
        mode = placements[k].mode
        allowed = placement_modes(m.family)
        check(mode in allowed, "incompatible placement for " + k)
        if mode == "object":
            selector = placements[k].selector
            check(
                primary and set(selector.labels) <= set(models[selector.via or primary[0]].labels),
                "unknown tracked ROI class",
            )
            if m.family == "simcc":
                check(
                    not selector.via and selector.labels == ["person"], "SimCC requires tracked person"
                )
        if not graph.test:
            receipt(home, tenant, "models", placements[k].artifact)
    entries = {}
    live = None
    uris = set()
    for s in graph.sources:
        raw = confined(home / "sources", tenant + "/" + s.ref + ".json").read_bytes()
        entry = json.loads(raw)
        check(entry["test"] is graph.test, "source namespace mismatch")
        is_live = entry["uri"].startswith(("rtsp://", "rtsps://"))
        check(live is None or is_live == live, "separate file replay and live sources")
        live = is_live
        check(not s.loop or (graph.test and not live), "loop is test-file only")
        check(entry["uri"] not in uris, "duplicate physical URI")
        uris.add(entry["uri"])
        entries[s.id] = {**s.model_dump(), "source_sha": sha(raw)}
    del uris
    if graph.pipeline.live_slots:
        check(live, "live_slots only supports RTSP")
        check(len(sources) <= graph.pipeline.live_slots, "source count exceeds live_slots")
    for p in graph.points:
        check(p.source in sources, "unknown calibration source")
        if p.locator:
            check(
                p.locator in models
                and models[p.locator].family in DETECTORS
                and p.label in models[p.locator].labels
                and placements[p.locator].mode in ("primary", "frame"),
                "invalid instrument locator",
            )
        if p.digital and p.digital.ocr:
            check(
                p.digital.ocr in models
                and models[p.digital.ocr].family == "ctc"
                and placements[p.digital.ocr].mode == "field",
                "invalid OCR",
            )
        if not graph.test:
            check(len(p.anchors) >= 2, "production points require two fixed registration references")
            receipt(home, tenant, "points", sha(canonical(p.model_dump())))
    point_data = {k: v.model_dump() for k, v in points.items()}
    for key, pt in points.items():
        if pt.extension:
            point_data[key]["implementation"] = resolution.plugin(pt.extension, pt.output)
    ordered, types = topological(graph, models, points, placements)
    for key, declared in contracts:
        check(types.get(key, "").split(":")[0] == declared, "behavior port type mismatch")
    nodes = []
    paths = {}
    requirements = {}
    used_points = set()
    for n in ordered:
        args = n.model_dump(exclude={"id", "op", "deps"})
        if n.op == "extension":
            args["implementation"] = resolution.plugin(n.call, "predicate")
            manifest = resolution.asset("plugin", n.call.plugin)
            check(manifest.input == types[n.deps[0]].split(":")[0], "plugin input type mismatch")
            check(bool(n.pose) == manifest.requires_pose, "plugin pose dependency mismatch")
            if not n.pose:
                args.pop("pose")
        if n.op == "gesture":
            args["person_crops"] = placements[n.model].mode == "object"
        node = {"id": n.id, "op": n.op, "deps": n.deps, "args": args}
        nodes.append(node)
        path = set().union(*(paths[d] for d in n.deps))
        paths[n.id] = path | {n.id}
        required = {getattr(n, k) for k in ("model", "pose") if getattr(n, k, None)}
        if hasattr(n, "point"):
            used_points.add(n.point)
            p = points[n.point]
            if p.locator:
                required.add(p.locator)
            if p.digital and p.digital.ocr:
                required.add(p.digital.ocr)
        if any(placements[k].mode == "object" for k in required):
            required.update({parent for k in required for parent in upstream[k]})
            required.add(primary[0])
        requirements[n.id] = required
    check(used_points == set(points), "unused point")
    used = {k: {} for k in models}
    rates = {s: [] for s in sources}
    by_id = {v["id"]: v for v in nodes}
    bindings = []
    seen_point = set()
    producers = {
        by_id[b.root]["args"]["point"]: b
        for b in graph.bindings
        if types[b.root] in ("reading", "device") and b.mode == "sample"
    }
    for b in graph.bindings:
        check(b.source in sources, "binding references unknown source")
        typ = types[b.root]
        check(not typ.startswith("boxes:"), "cluster untracked detections before opening incidents")
        if typ in ("reading", "device"):
            expected = {"sample"}
        elif typ == "heartbeat":
            expected = {"health"}
        elif typ == "pulse":
            expected = {"counter", "pulse"}
        elif typ in ("inspect", "sequence"):
            expected = {"pulse"}
        else:
            expected = {"alarm"}
        check(b.mode in expected, f"{b.id}: {typ} cannot use {b.mode}")
        check(not b.record or live, "smart record requires live RTSP")
        if b.mode == "health":
            check(
                not (b.review or b.record or b.evidence or b.schedule),
                "stream faults have no frame or schedule",
            )
        if typ == "inspect":
            check(b.review, "inspection requires asynchronous review")
        if b.mode in ("pulse", "counter", "health"):
            check(b.hits == 1 and b.hold_ms == 0, "pulse/health roots cannot debounce")
        if typ == "device":
            check(not b.limits, "numeric limits require a meter")
        path = paths[b.root]
        involved = [n for n in nodes if n["id"] in path]
        if not graph.test:
            # Single-frame image classifiers cannot establish smoking or phone use.
            for cue, code in (("smoking", "X01"), ("phone", "X02")):
                cues = [
                    n
                    for n in involved
                    if n["op"] == "attribute"
                    and n["args"]["label"] in {cue, "cell_phone" if cue == "phone" else "cigarette"}
                ]
                if b.code == code or cues:

                    def necessary(i, cue=cue):
                        v = by_id[i]
                        if v["op"] == "gesture":
                            return v["args"]["action"] == cue
                        if v["op"] in ("not", "conflict", "sequence", "count", "occupancy"):
                            return False
                        if v["op"] == "any":
                            return all(necessary(x) for x in v["deps"])
                        return any(necessary(x) for x in v["deps"])

                    check(
                        necessary(b.root) and b.hits >= 2 and b.hold_ms > 0,
                        "X01/X02 require sustained person, pose, hand and object evidence",
                    )
        required = set().union(*(requirements[k] for k in path))
        calibs = {}
        for n in involved:
            if n["op"] in ("reading", "device"):
                key = n["args"]["point"]
                check(points[key].source == b.source, "point belongs to a different camera")
                if b.mode == "sample":
                    check(
                        key not in seen_point,
                        "duplicate point binding, attach limits to existing sample",
                    )
                    seen_point.add(key)
                device = points[key].device
                if b.mode == "sample" and device and device.blink:
                    check(
                        b.period_ms * max(2, b.hits) <= device.blink.min_phase_ms
                        and b.hold_ms + b.period_ms <= device.blink.min_phase_ms,
                        "insufficient sampling for lamp phases",
                    )
                calibs[key] = dict(point_data[key])
                if b.mode != "sample" and key in producers:
                    calibs[key]["producer"] = producers[key].model_dump()
        for k in required:
            used[k][b.source] = min(used[k].get(b.source, 3600000), b.period_ms)
        rates[b.source].append(b.period_ms)
        raw = b.model_dump()
        if b.review_policy:
            policy = resolution.asset("review", b.review_policy)
            prompt = resolution.asset("prompt", policy.prompt)
            vlm = resolution.asset("vlm", policy.vlm)

            def addr(asset):
                return resolution.pins[(asset.kind, asset.id, asset.version)]["digest"]

            raw["review_config"] = {
                **policy.model_dump(exclude={"title", "description", "kind"}),
                "digest": addr(policy),
                "prompt_sha": addr(prompt),
                "vlm_sha": addr(vlm),
                "provider": vlm.provider,
                "model": vlm.model,
            }
            if "conflict" in policy.triggers:
                check(
                    any(n["op"] == "conflict" for n in involved),
                    "conflict review needs an explicit conflict predicate",
                )
            if "inspection" in policy.triggers:
                check(typ == "inspect", "use an inspect binding")
            if "jump" in policy.triggers:
                check(b.limits and b.limits.jump is not None, "jump review needs a jump detector")
        signature = {
            "binding": raw,
            "operators": sorted(involved, key=lambda node: node["id"]),
            "models": {k: placements[k].model_dump() for k in required},
            "points": calibs,
            "source": entries[b.source],
        }
        bindings.append({**raw, "fingerprint": sha(canonical(signature))})
    for k, r in rates.items():
        check(bool(r), "unbound source")
        # Sample no slower than the fastest consumer; individual clocks below
        # operate on source PTS and dispatch a union of due model placements.
        entries[k]["period_ms"] = min(60_000, min(r), max(1, sources[k].silence_ms // 3))
    engines = []
    for uid, k in enumerate(sorted(placements, key=lambda item: len(upstream[item])), 1):
        check(bool(used[k]), "unused model " + k)
        engines.append(
            {
                **placements[k].model_dump(),
                "uid": uid,
                "sources": sorted(used[k]),
                "period_ms": min(used[k].values()),
                "engine": originals[k].model_dump(),
                **({"canonical_labels": models[k].labels} if aliases.get(k) else {}),
            }
        )
    plan = {
        "abi": "ais-graph/4",
        "key": {"tenant": tenant, "graph": graph.graph, "test": graph.test},
        "revision": revision,
        "gpu": graph.gpu,
        "pipeline": graph.pipeline.model_dump(),
        "live": live,
        "sources": list(entries.values()),
        "models": engines,
        "nodes": nodes,
        "bindings": bindings,
        "points": point_data,
        "assets": [resolution.pins[key] for key in sorted(resolution.pins)],
        "extensions": resolution.extensions,
        "runtime": __version__,
    }
    check(len(resolution.extensions) <= 16, "extension worker budget exceeded")
    check_compiled(home, tenant, graph.test, plan)
    data = canonical(plan)
    check(len(data) <= 2 * 1024 * 1024, "graph exceeds node limit")
    return data, sha(data)
