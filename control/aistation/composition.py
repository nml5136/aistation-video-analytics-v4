"""Compile bounded, typed declarative behaviors and business instances into a native DAG.

A parameter can replace one value. There is no eval, string interpolation, import,
file access, expression language or executable code in a template.
"""

from __future__ import annotations

from pydantic import TypeAdapter

from .assets import Behavior, FleetInstance, InstanceSpec, Template
from .catalog import Resolution
from .common import canonical, check, identifier, sha
from .models import load_engine
from .ports import PORTS, arity
from .schema import Graph, Operator

OPERATORS = TypeAdapter(Operator)


def _render(obj, values, used, depth=0):
    check(depth < 32, "template nesting limit")
    if isinstance(obj, dict):
        if "$param" in obj:
            key = obj["$param"]
            check(
                len(obj) == 1 and isinstance(key, str) and key in values, "unknown parameter reference"
            )
            used.add(key)
            return values[key]
        return {k: _render(v, values, used, depth + 1) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_render(v, values, used, depth + 1) for v in obj]
    return obj


def _name(x):
    check(isinstance(x, str), "name required")
    return identifier(x)


def validate_template_graph(graph):
    for section in ("sources", "nodes", "points", "bindings", "models"):
        items = graph.get(section, [])
        check(
            isinstance(items, list) and all(isinstance(x, dict) for x in items),
            "invalid template section",
        )
        check(len({_name(x.get("id")) for x in items}) == len(items), "duplicate template id")
    sources = {s["id"] for s in graph["sources"]}
    nodes = {n["id"]: n for n in graph["nodes"]}
    check(len(nodes) <= 256 and len(sources) <= 64, "oversized template")
    seen = set()

    def visit(key, path):
        check(key in nodes and key not in path, "unknown or cyclic template dependency")
        if key in seen:
            return
        node = nodes[key]
        op = _name(node.get("op"))
        check(op in PORTS, "unknown template operator")
        deps = node.get("deps", [])
        low, high = arity(op)
        check(isinstance(deps, list) and low <= len(deps) <= high, "wrong template input count")
        if op == "behavior":
            check(isinstance(node.get("inputs"), dict) and node["inputs"], "missing behavior inputs")
            deps = node["inputs"].values()
        for edge in deps:
            visit(_name(edge), path | {key})
        seen.add(key)

    for b in graph["bindings"]:
        check(_name(b.get("source")) in sources, "unknown template source")
        visit(_name(b.get("root")), set())
    check(seen == set(nodes), "unreachable template operator")


def validate_definition(item):
    used = set()
    raw = item.nodes if isinstance(item, Behavior) else item.graph
    _render(raw, item.parameters, used)
    check(used == item.parameters.keys(), "unreferenced parameters")
    if isinstance(item, Template):
        check(
            set(raw) <= {"models", "sources", "bindings", "nodes", "points", "pipeline", "gpu"},
            "forbidden template key",
        )
        check(
            all(isinstance(raw.get(k), list) and raw[k] for k in ("sources", "nodes", "bindings")),
            "incomplete template graph",
        )
        validate_template_graph(raw)
        check(
            isinstance(raw.get("models", []), list)
            and all(
                isinstance(m, dict) and not {"provider", "artifact"} & m.keys()
                for m in raw.get("models", [])
            ),
            "models must be abstract slots",
        )
        check(
            {_name(m.get("id")) for m in raw.get("models", [])} == item.providers.keys(),
            "model slots mismatch",
        )
        return
    ids = {_name(n.get("id")) for n in item.nodes}
    check(len(ids) == len(item.nodes) and item.root in ids, "invalid behavior root or repeated id")
    known = PORTS
    ports = set()
    deps = {}
    for n in item.nodes:
        check(
            _name(n.get("op")) in known and n["op"] != "behavior",
            "unknown or recursive behavior operation",
        )
        d = n.get("deps", [])
        check(isinstance(d, list) and all(isinstance(v, str) for v in d), "invalid behavior dependency")
        low, high = arity(n["op"])
        check(low <= len(d) <= high and len(d) == len(set(d)), "wrong behavior input count")
        ports.update(v[1:] for v in d if v.startswith("$"))
        deps[n["id"]] = [v for v in d if not v.startswith("$")]
    check(ports == item.inputs.keys(), "behavior inputs mismatch")
    seen = set()

    def visit(i, path):
        check(i in ids and i not in path, "missing or cyclic behavior dependency")
        if i not in seen:
            for d in deps[i]:
                visit(d, path | {i})
            seen.add(i)

    visit(item.root, set())
    check(seen == ids, "unreachable behavior step")
    by_id = {n["id"]: n for n in item.nodes}
    types = {"$" + k: {v} for k, v in item.inputs.items()}

    def infer(i):
        if i not in types:
            n = by_id[i]
            args = [infer(j) for j in n.get("deps", [])]
            accept, outputs = PORTS[n["op"]]
            for j, actual in enumerate(args):
                allowed = {"track", "cluster"} if n["op"] == "gate" and j == 0 else set(accept)
                check(actual & allowed, "behavior port type mismatch")
            if outputs == ["same"]:
                types[i] = set.intersection(*args) & set(accept)
            elif outputs == ["first"]:
                types[i] = args[0] & {"track", "cluster"}
            else:
                types[i] = set(outputs)
            check(types[i], "behavior port type mismatch")
        return types[i]

    check(item.output in infer(item.root), "behavior output port type mismatch")


def instantiate(resolution: Resolution, request: InstanceSpec):
    if isinstance(request, FleetInstance):
        from .presets import fleet

        return fleet(
            request.graph,
            {key: instantiate(resolution, item) for key, item in request.cameras.items()},
            request.live_slots,
        )
    item = resolution.asset("template", request.template)
    check(request.providers.keys() == item.providers.keys(), "fill every declared model slot")
    graph = _render(item.graph, item.bind(request.values), set())
    for model in graph.get("models", []):
        slot = item.providers[model["id"]]
        provider = request.providers[model["id"]]
        check(
            (slot.capability, slot.contract) == (provider.capability, provider.contract),
            "template slot contract mismatch",
        )
        digest, labels = resolution.model(provider)
        engine = load_engine(resolution.catalog.home, digest, False)
        check(
            set(slot.labels) <= {labels.get(x, x) for x in engine.labels},
            "provider missing required classes",
        )
        model["provider"] = provider.model_dump()
    return Graph.model_validate(
        {**graph, "graph": request.graph, "test": bool(resolution.catalog.scope[1]), "instance": request}
    )


def expand(resolution, graph):
    contracts = []
    steps = []
    for n in graph.nodes:
        if n.op != "behavior":
            steps.append(n)
            continue
        recipe = resolution.asset("behavior", n.behavior)
        check(not n.deps and n.inputs.keys() == recipe.inputs.keys(), "use named behavior input ports")
        contracts.extend((n.inputs[k], v) for k, v in recipe.inputs.items())
        contracts.append((n.id, recipe.output))
        local = {
            v["id"]: (
                n.id
                if v["id"] == recipe.root
                else "impl." + sha(canonical([n.id, v["id"], recipe.id, recipe.version]))[:32]
            )
            for v in recipe.nodes
        }
        for v in _render(recipe.nodes, recipe.bind(n.params), set()):
            deps = [n.inputs[k[1:]] if k.startswith("$") else local[k] for k in v.get("deps", [])]
            steps.append(OPERATORS.validate_python({**v, "id": local[v["id"]], "deps": deps}))
            check(len(steps) <= 256, "expanded graph exceeds node budget")
    check(
        len(steps) <= 256 and len({s.id for s in steps}) == len(steps),
        "node count or name collision after expansion",
    )
    return graph.model_copy(update={"nodes": steps}), contracts
