"""Port metadata for offline validation, algorithm discovery and future config editors."""

from __future__ import annotations

from .common import check
from .models import DETECTORS

# Inputs are accepted types for one dependency. gate gives its subject port separately.
SUBJECTS = ["track", "cluster"]
DETECTIONS = [*SUBJECTS, "boxes"]
PREDICATES = [*SUBJECTS, "scene"]
PORTS = {
    "objects": ([], ["track", "boxes"]),
    "reading": ([], ["reading"]),
    "device": ([], ["device"]),
    "quality": ([], ["quality"]),
    "heartbeat": ([], ["heartbeat"]),
    "inspect": ([], ["inspect"]),
    "inside": (DETECTIONS, ["same"]),
    "clusters": (["track", "boxes"], ["cluster"]),
    "count": (DETECTIONS, ["scene"]),
    "occupancy": (DETECTIONS, ["scene"]),
    "compare": (["reading"], ["scene"]),
    "state_is": (["device"], ["scene"]),
    "gate": (["scene"], ["first"]),
    "extension": (["track", "scene"], ["same"]),
    "behavior": ([], ["declared"]),
    "sequence": (["scene"], ["sequence"]),
    "not": (["scene"], ["scene"]),
    **{
        name: (["track"], ["track"])
        for name in ("direction", "stationary", "associate", "attribute", "gesture", "fall", "roi")
    },
    **{name: (["track"], ["pulse"]) for name in ("cross", "climb")},
    **{name: (PREDICATES, ["same"]) for name in ("all", "any", "hold", "conflict")},
}
MANY = {"all", "any", "gate", "sequence", "conflict"}


def arity(op):
    if op in MANY:
        return 2, 16
    return (1, 1) if PORTS[op][0] else (0, 0)


def placements(family):
    if family in DETECTORS:
        return ["primary", "frame", "object"]
    return ["object", "field"] if family == "ctc" else ["object"]


def operator_metadata(mapping):
    check(set(mapping) == set(PORTS), "operator metadata missing")
    result = {}
    for op, (inputs, outputs) in PORTS.items():
        low, high = arity(op)
        result[op] = {
            "schema": mapping[op],
            "min_dependencies": low,
            "max_dependencies": high,
            "inputs": inputs,
            "outputs": outputs,
            "first_input": SUBJECTS if op == "gate" else inputs,
            "same_identity": op in ("all", "any", "conflict"),
            "named_inputs": op == "behavior",
            "tracked_counts_only": op == "sequence",
        }
    return result
