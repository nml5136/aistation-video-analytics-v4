"""Versioned, data-only catalog contracts. Network inputs never name code or local paths."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import Field, TypeAdapter, model_validator

from .common import Digest, Name, Strict, canonical, check, identifier


class Ref(Strict):
    id: Name
    version: Name


class Provider(Ref):
    variant: Name = "default"
    capability: Name
    contract: Name = "1"


class Parameter(Strict):
    type: Literal["integer", "number", "boolean", "string", "name", "polygon", "line", "box", "strings"]
    title: str = Field(min_length=1, max_length=128)
    description: str = Field(default="", max_length=512)
    unit: str = Field(default="", max_length=32)
    default: Any = None
    minimum: float | None = None
    maximum: float | None = None
    choices: list[str] = Field(default_factory=list, max_length=128)

    @model_validator(mode="after")
    def valid(self):
        if self.minimum is not None or self.maximum is not None:
            check(self.type in ("number", "integer"), "only numbers have bounds")
        if self.minimum is not None and self.maximum is not None:
            check(self.minimum <= self.maximum, "invalid parameter range")
        if self.choices:
            check(
                self.type in ("name", "string") and len(self.choices) == len(set(self.choices)),
                "invalid parameter choices",
            )
        if self.default is not None:
            self.parse(self.default)
        return self

    def parse(self, x):
        if self.type in ("integer", "number"):
            check(
                type(x) in (int, float)
                and (self.type == "number" or type(x) is int)
                and abs(x) <= 1e100
                and math.isfinite(x),
                "expected bounded number",
            )
            check(
                (self.minimum is None or x >= self.minimum)
                and (self.maximum is None or x <= self.maximum),
                "parameter outside bounds",
            )
        elif self.type == "boolean":
            check(type(x) is bool, "expected boolean")
        elif self.type in ("name", "string"):
            check(
                isinstance(x, str) and len(x) <= 512 and (not self.choices or x in self.choices),
                "invalid string parameter",
            )
            if self.type == "name":
                identifier(x)
        elif self.type == "strings":
            check(
                isinstance(x, list)
                and 1 <= len(x) <= 128
                and all(isinstance(v, str) and 0 < len(v) <= 128 for v in x),
                "invalid string list",
            )
        else:
            from .schema import Box, Line, Polygon, check_box, check_polygon

            geometry = TypeAdapter({"polygon": Polygon, "line": Line, "box": Box}[self.type])
            x = geometry.validate_python(x)
            if self.type == "polygon":
                check_polygon(x)
            if self.type == "line":
                check(x[0] != x[1], "line endpoints must differ")
            if self.type == "box":
                check_box(x)
            # Parameters may flow into another operator's untyped parameter map.
            # Use the same representation before and after an API/SQLite round trip.
            return geometry.dump_python(x, mode="json")
        return x


class Described(Ref):
    title: str = Field(min_length=1, max_length=128)
    description: str = Field(default="", max_length=1024)


class Parameterized(Described):
    parameters: dict[Name, Parameter] = Field(default_factory=dict, max_length=64)

    def bind(self, values):
        check(isinstance(values, dict) and values.keys() <= self.parameters.keys(), "unknown parameter")
        result = {}
        for k, field in self.parameters.items():
            x = values.get(k, field.default)
            check(x is not None, "missing parameter " + k)
            result[k] = field.parse(x)
        return result


class Plugin(Parameterized):
    kind: Literal["plugin"] = "plugin"
    abi: Literal["ais-extension/1"]
    binary_sha: Digest
    input: Literal["track", "scene", "rgb"]
    output: Literal["predicate", "measurement", "state"]
    timeout_ms: int = Field(default=25, ge=1, le=250)
    max_items: int = Field(default=64, ge=1, le=128)
    requires_pose: bool = False

    @model_validator(mode="after")
    def valid(self):
        check((self.input == "rgb") == (self.output != "predicate"), "invalid plugin ports")
        check(not self.requires_pose or self.input == "track", "pose needs track input")
        return self


class ModelAsset(Described):
    kind: Literal["model"] = "model"
    variants: dict[Name, Digest] = Field(min_length=1, max_length=32)
    capabilities: dict[Name, Name] = Field(min_length=1, max_length=64)
    labels: dict[str, str] = Field(
        default_factory=dict, max_length=2048, description="source to canonical label"
    )
    dataset: Ref | None = None
    training: str = Field(default="", max_length=512)
    build_sha: Digest | None = None
    metrics: dict[Name, float] = Field(default_factory=dict, max_length=128)


class Dataset(Described):
    kind: Literal["dataset"] = "dataset"
    manifest_sha: Digest
    split: Literal["training", "validation", "blind", "replay"]
    samples: int = Field(gt=0)
    license_ref: str = Field(min_length=1, max_length=256)
    group: Name


class Behavior(Parameterized):
    kind: Literal["behavior"] = "behavior"
    inputs: dict[Name, Literal["track", "scene", "reading", "device", "boxes", "cluster"]] = Field(
        min_length=1, max_length=16
    )
    output: Literal["track", "scene", "pulse", "cluster"]
    nodes: list[dict[str, Any]] = Field(min_length=1, max_length=64)
    root: Name


class Slot(Strict):
    capability: Name
    contract: Name = "1"
    labels: list[str] = Field(default_factory=list, max_length=128)


class Template(Parameterized):
    kind: Literal["template"] = "template"
    scenes: list[Literal["personnel", "instrument", "equipment", "spatial"]] = Field(
        min_length=1, max_length=4
    )
    providers: dict[Name, Slot] = Field(default_factory=dict, max_length=24)
    graph: dict[str, Any]


class Instance(Strict):
    template: Ref
    graph: Name
    values: dict[Name, Any] = Field(default_factory=dict, max_length=64)
    providers: dict[Name, Provider] = Field(default_factory=dict, max_length=24)


class FleetInstance(Strict):
    """Compose independently parameterized single-camera templates in one native graph."""

    graph: Name
    cameras: dict[Name, Instance] = Field(min_length=1, max_length=64)
    live_slots: int = Field(default=0, ge=0, le=64)


InstanceSpec = Instance | FleetInstance
instance_adapter = TypeAdapter(InstanceSpec)


class Prompt(Described):
    kind: Literal["prompt"] = "prompt"
    instruction: str = Field(min_length=1, max_length=3000)


class VisionModel(Described):
    kind: Literal["vlm"] = "vlm"
    provider: Name
    model: str = Field(min_length=1, max_length=200)
    # Provider endpoints, keys and allowed deployments are local reviewer configuration only.


class ReviewPolicy(Described):
    kind: Literal["review"] = "review"
    prompt: Ref
    vlm: Ref
    triggers: list[
        Literal["always", "manual", "confidence", "conflict", "sample", "change", "jump", "inspection"]
    ] = Field(min_length=1, max_length=8)
    min_score: float = Field(default=0, ge=0, le=1)
    max_score: float = Field(default=1, ge=0, le=1)
    sample_rate: float = Field(default=0, ge=0, le=1)
    before_frames: int = Field(default=3, ge=0, le=3)
    after_frames: int = Field(default=0, ge=0, le=3)
    spacing_ms: int = Field(default=500, ge=100, le=1500)
    cooldown_ms: int = Field(default=0, ge=0, le=3600000)
    timeout_ms: int = Field(default=10000, ge=100, le=60000)
    max_per_minute: int = Field(default=10, ge=1, le=600)

    @model_validator(mode="after")
    def valid(self):
        check(self.min_score <= self.max_score, "confidence range")
        check(len(set(self.triggers)) == len(self.triggers), "duplicate trigger")
        check(
            not set(self.triggers) & {"manual", "always"} or len(self.triggers) == 1, "exclusive trigger"
        )
        check(("sample" in self.triggers) == (self.sample_rate > 0), "set sample rate for sampling only")
        return self


class EventPort(Strict):
    graph: Name
    source: Name
    binding: Name
    transitions: list[Name] = Field(
        default_factory=lambda: ["OPEN", "PULSE", "CHANGE"], min_length=1, max_length=16
    )
    state: Name | None = None
    unit: str | None = Field(default=None, min_length=1, max_length=24)
    above: float | None = None
    below: float | None = None

    @model_validator(mode="after")
    def valid(self):
        bounds = int(self.above is not None) + int(self.below is not None)
        check(
            bounds == int(self.unit is not None) and not (bounds and self.state),
            "use one numeric bound with unit or a state",
        )
        return self


class Correlation(Described):
    kind: Literal["correlation"] = "correlation"
    ports: list[EventPort] = Field(min_length=2, max_length=8)
    mode: Literal["all", "sequence"] = "all"
    window_ms: int = Field(ge=1, le=3600000)
    lateness_ms: int = Field(default=1000, ge=0, le=60000)
    code: Name

    @model_validator(mode="after")
    def valid(self):
        check(
            len({(p.graph, p.source, p.binding) for p in self.ports}) == len(self.ports),
            "duplicate correlation port",
        )
        return self


Asset = Annotated[
    ModelAsset
    | Dataset
    | Plugin
    | Behavior
    | Template
    | Prompt
    | VisionModel
    | ReviewPolicy
    | Correlation,
    Field(discriminator="kind"),
]
adapter = TypeAdapter(Asset)


class Change(Strict):
    digest: Digest
    expected: Literal["DRAFT", "VALIDATED", "RELEASED", "DISABLED"]
    target: Literal["VALIDATED", "RELEASED", "DISABLED", "RETIRED"]
    reason: str = Field(min_length=1, max_length=256)


class Invocation(Strict):
    plugin: Ref
    params: dict[Name, Any] = Field(default_factory=dict, max_length=64)


def freeze(item):
    data = canonical(item.model_dump())
    check(len(data) <= 256 * 1024, "oversized catalog entry")
    return data
