"""Public v4 graph language. All geometry is in the camera's own normalized plane."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from .assets import InstanceSpec, Invocation, Provider, Ref
from .common import Digest, Name, Strict, check

Ratio = Annotated[float, Field(ge=0, le=1)]
Ms = Annotated[int, Field(ge=0, le=86_400_000)]
Point = tuple[Ratio, Ratio]
Box = tuple[Ratio, Ratio, Ratio, Ratio]
Line = tuple[Point, Point]
Polygon = Annotated[list[Point], Field(min_length=3, max_length=128)]


def area(points):
    return sum(p[0] * q[1] - p[1] * q[0] for p, q in zip(points, points[1:] + points[:1])) / 2


def check_polygon(points):
    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    check(abs(area(points)) > 1e-7, "zero-area polygon")
    edges = list(zip(points, points[1:] + points[:1]))
    for i, (a, b) in enumerate(edges):
        check(math.dist(a, b) >= 1e-5, "duplicate vertex")
        for j, (c, d) in enumerate(edges):
            if j <= i + 1 or (i == 0 and j == len(edges) - 1):
                continue
            if any(
                max(a[k], b[k]) < min(c[k], d[k]) or max(c[k], d[k]) < min(a[k], b[k]) for k in (0, 1)
            ):
                continue
            check(
                side(a, b, c) * side(a, b, d) > 0 or side(c, d, a) * side(c, d, b) > 0,
                "self-intersecting polygon",
            )


def check_box(b):
    x, y, w, h = b
    check(w > 0.001 and h > 0.001 and x + w <= 1.0000001 and y + h <= 1.0000001, "invalid relative box")


class Quality(Strict):
    dark: float = Field(default=14, ge=0, le=128)
    bright: float = Field(default=245, ge=128, le=255)
    contrast: float = Field(default=6, ge=0, le=100)
    sharpness: float = Field(default=4, ge=0, le=1000)
    freeze_ms: Ms = 5_000
    freeze_diff: float = Field(default=0.05, ge=0, le=20)
    shift_px: int = Field(default=0, ge=0, le=16)
    static: bool = False

    @model_validator(mode="after")
    def thresholds(self):
        check(self.dark < self.bright, "dark/bright overlap")
        return self


class Pipeline(Strict):
    timeout_us: int = Field(default=40000, ge=1000, le=500000)
    queue: int = Field(default=4, ge=1, le=64)
    latency_ms: int = Field(default=200, ge=0, le=60000)
    tracker: Literal["nvdcf", "nvsort", "iou", "off"] = "nvdcf"
    surface: Literal["nv12", "rgba"] = "nv12"
    pre_sec: int = Field(default=6, ge=0, le=90)
    post_sec: int = Field(default=8, ge=1, le=180)
    budget_mb: int = Field(default=3072, ge=128, le=65536)
    live_slots: int = Field(
        default=0,
        ge=0,
        le=64,
        description="Reserve tracker capacity for in-place RTSP source changes. Zero uses a fixed source set.",
    )
    trace: bool = False


class Source(Strict):
    id: Name
    ref: Name
    silence_ms: int = Field(default=5000, ge=500, le=600000)
    loop: bool = False
    quality: Quality = Field(default_factory=Quality)


class ObjectSelector(Strict):
    """Crop primary tracks or an unambiguous child detection. Keep the root identity."""

    via: Name | None = Field(
        default=None, description="Upstream object detector. Omit to select primary tracks."
    )
    labels: list[str] = Field(min_length=1, max_length=64)
    window: Box = (0, 0, 1, 1)
    min_score: Ratio = 0
    min_width: int = Field(default=8, ge=1, le=4096)
    min_height: int = Field(default=8, ge=1, le=4096)

    @model_validator(mode="after")
    def validate_selector(self):
        check_box(self.window)
        check(len(set(self.labels)) == len(self.labels), "duplicate ROI label")
        return self


class Placement(Strict):
    id: Name
    artifact: Digest | None = None
    provider: Provider | None = None
    mode: Literal["primary", "frame", "person", "object", "field"]
    selector: ObjectSelector | None = None
    limit: int = Field(default=16, ge=1, le=128)
    margin: Ratio = 0.1

    @model_validator(mode="after")
    def validate_placement(self):
        check(
            (self.artifact is None) != (self.provider is None), "choose exactly one provider or artifact"
        )
        if self.mode == "person":
            check(self.selector is None, "person shorthand already selects a subject")
            self.mode = "object"
            self.selector = ObjectSelector(labels=["person"], min_height=16)
        check(
            (self.mode == "object") == (self.selector is not None), "object placement requires selector"
        )
        return self


class Anchor(Strict):
    box: Box
    # 12 x 12 luminance patch, immutable and scoped to the point & calibration version.
    pixels: list[Annotated[int, Field(ge=0, le=255)]] = Field(min_length=144, max_length=144)

    @model_validator(mode="after")
    def validated(self):
        check_box(self.box)
        check(max(self.pixels) - min(self.pixels) >= 30, "featureless registration patch")
        return self


class Analog(Strict):
    center: Point = (0.5, 0.5)
    radius: float = Field(default=0.43, ge=0.15, le=0.5)
    ticks: list[tuple[float, float]] = Field(min_length=2, max_length=64)
    dead_arcs: list[tuple[float, float]] = Field(default_factory=list, max_length=8)
    clockwise: bool = True
    dark_needle: bool = True
    ring_min: Ratio = 0.48
    needle_min: Ratio = 0.59

    @model_validator(mode="after")
    def valid(self):
        direction = 1 if self.clockwise else -1
        total = 0.0
        check(
            all(0 <= a < 360 and 0 <= b < 360 and a != b for a, b in self.dead_arcs), "invalid dead arc"
        )
        for (a, x), (b, y) in zip(self.ticks, self.ticks[1:]):
            check(
                0 <= a < 360 and 0 <= b < 360 and y > x,
                "ticks must be [angle, value] with increasing values",
            )
            local = (direction * (b - a)) % 360
            check(local >= 0.5, "duplicate dial angle")
            total += local
        check(5 < total < 359.5, "invalid active sweep")
        return self


class Digital(Strict):
    digits: list[Box] = Field(default_factory=list, max_length=16)
    decimals: int = Field(default=0, ge=0, le=12)
    sign: Box | None = None
    dot: Box | None = None
    forbidden: list[Box] = Field(default_factory=list, max_length=24)
    light_on_dark: bool = True
    threshold: int = Field(default=130, ge=1, le=254)
    ocr: Name | None = None
    length: int = Field(default=0, ge=0, le=16)

    @model_validator(mode="after")
    def validated(self):
        for box in [*self.digits, *self.forbidden, self.sign, self.dot]:
            if box is not None:
                check_box(box)
        if not self.ocr:
            check(len(self.digits) > self.decimals, "missing digit boxes")
            check(
                bool(self.dot) == bool(self.decimals), "visible dot required when decimals are expected"
            )
            check(
                all(x[0] + x[2] <= y[0] + 1e-6 for x, y in zip(self.digits, self.digits[1:])),
                "overlapping or disordered digits",
            )
            self.length = len(self.digits)
        else:
            check(self.length > self.decimals, "fixed OCR field length required")
        return self


class Blink(Strict):
    min_phase_ms: int = Field(default=300, ge=50, le=30000)
    max_phase_ms: int = Field(default=1500, ge=100, le=60000)
    cycles: int = Field(default=2, ge=2, le=8)
    jitter: float = Field(default=0.35, ge=0.05, le=0.80)

    @model_validator(mode="after")
    def valid(self):
        check(self.min_phase_ms < self.max_phase_ms, "invalid lamp phase range")
        return self


class Device(Strict):
    area: Box
    reference: float = 0
    threshold: int = Field(default=90, ge=1, le=254)
    change: Ratio = 0.12
    blink: Blink | None = None

    @model_validator(mode="after")
    def validated(self):
        check_box(self.area)
        return self


class PointConfig(Strict):
    id: Name
    version: Name
    source: Name
    kind: Literal["analog", "digital", "lamp", "valve", "surface", "extension"]
    extension: Invocation | None = None
    output: Literal["measurement", "state"] | None = None
    quad: tuple[Point, Point, Point, Point]
    width: int = Field(ge=32, le=1024)
    height: int = Field(ge=24, le=1024)
    unit: str = Field(max_length=24)
    scale: float = Field(default=1, gt=0, le=1.0e9)
    minimum: float = -1.0e12
    maximum: float = 1.0e12
    anchors: list[Anchor] = Field(default_factory=list, max_length=8)
    max_shift: int = Field(default=5, ge=0, le=24)
    correlation: float = Field(default=0.78, ge=0.5, le=1)
    locator: Name | None = None
    label: str | None = None
    match_iou: float = Field(default=0.6, ge=0.25, le=1.0)
    analog: Analog | None = None
    digital: Digital | None = None
    device: Device | None = None

    @model_validator(mode="after")
    def valid(self):
        check_polygon(self.quad)
        check(area(self.quad) > 0, "quad order TL,TR,BR,BL required")
        for i in range(4):
            check(area([self.quad[i - 2], self.quad[i - 1], self.quad[i]]) > 0, "quad must be convex")
        for i, anchor in enumerate(self.anchors):
            x, y, w, h = anchor.box
            check(
                w * self.width >= 11.99 and h * self.height >= 11.99,
                "registration patch smaller than 12x12",
            )
            for other in self.anchors[:i]:
                a, b, c, d = other.box
                check(
                    x + w <= a or a + c <= x or y + h <= b or b + d <= y,
                    "registration patches must be disjoint",
                )
        check(
            (self.kind == "extension") == (self.extension is not None) == (self.output is not None),
            "extension point needs plugin and output",
        )
        check(bool(self.locator) == bool(self.label), "locator and label must be paired")
        check(self.minimum < self.maximum, "invalid measurement range")
        check(
            (self.analog is not None) == (self.kind == "analog")
            and (self.digital is not None) == (self.kind == "digital")
            and (self.device is not None) == (self.kind in {"lamp", "valve", "surface"}),
            "point type mismatch",
        )
        check(
            self.kind == "lamp" or not self.device or self.device.blink is None, "blink requires a lamp"
        )
        if not self.device and self.output != "state":
            check(bool(self.unit.strip()), "bind a unit to the point")
        if self.analog:
            a = self.analog
            radius = a.radius * min(self.width, self.height)
            check(
                min(a.center[0], 1 - a.center[0]) * self.width >= radius
                and min(a.center[1], 1 - a.center[1]) * self.height >= radius,
                "dial extends beyond rectified ROI",
            )
        return self


class Limits(Strict):
    high: float | None = None
    low: float | None = None
    hysteresis: float = Field(default=0, ge=0)
    jump: float | None = Field(default=None, gt=0)
    unreadable_ms: Ms = 3000
    stale_ms: int = Field(default=60000, ge=100, le=86400000)

    @model_validator(mode="after")
    def valid(self):
        if self.low is not None and self.high is not None:
            check(self.low + self.hysteresis * 2 < self.high, "low/high hysteresis overlap")
        return self


class Window(Strict):
    # Local civil minutes. The weekday applies to the start of an overnight window.
    weekdays: list[Annotated[int, Field(ge=1, le=7)]] = Field(
        default_factory=lambda: list(range(1, 8)), min_length=1, max_length=7
    )
    start: int = Field(ge=0, lt=1440)
    end: int = Field(ge=0, le=1440)
    offset_minutes: int = Field(default=480, ge=-720, le=840)

    @model_validator(mode="after")
    def valid(self):
        check(self.start != self.end, "empty schedule")
        return self


class Vertex(Strict):
    id: Name
    deps: list[Name] = Field(default_factory=list, max_length=16)


class Objects(Vertex):
    op: Literal["objects"]
    model: Name
    labels: list[str] = Field(min_length=1, max_length=64)
    score: Ratio = 0.4
    min_height: Ratio = 0.01


class Inside(Vertex):
    op: Literal["inside"]
    zone: Polygon
    exclude: list[Polygon] = Field(default_factory=list, max_length=16)
    anchor: Literal["foot", "center"] = "foot"


class Cross(Vertex):
    op: Literal["cross"]
    line: Line
    direction: Literal["both", "positive", "negative"] = "both"
    band: Ratio = 0.005
    distance: Ratio = 0.015
    rearm: Ratio = 0.035
    dedup_ms: Ms = 500


class Direction(Vertex):
    op: Literal["direction"]
    degrees: float = Field(ge=0, lt=360)
    tolerance: float = Field(default=35, ge=1, le=180)
    distance: Ratio = 0.05
    window_ms: Ms = 1000


class Stationary(Vertex):
    op: Literal["stationary"]
    radius: Ratio = 0.02


class Associate(Vertex):
    op: Literal["associate"]
    model: Name
    positive: str
    negative: str
    part: Literal["head", "torso"]
    score: Ratio = 0.45
    min_height: Ratio = 0.06
    ambiguity: Ratio = 0.09


class Cluster(Vertex):
    op: Literal["clusters"]
    iou: Ratio = 0.2
    distance: Ratio = 0.06
    ttl_ms: Ms = 5000


class Attribute(Vertex):
    op: Literal["attribute"]
    model: Name
    label: str
    score: Ratio = 0.65


class Gesture(Vertex):
    op: Literal["gesture"]
    model: Name
    pose: Name
    label: str
    action: Literal["smoking", "phone"]
    score: Ratio = 0.45
    visibility: Ratio = 0.35


class Fall(Vertex):
    op: Literal["fall"]
    pose: Name
    visibility: Ratio = 0.35
    drop: Ratio = 0.13
    window_ms: Ms = 1300
    require_transition: bool = True


class Climb(Vertex):
    op: Literal["climb"]
    pose: Name
    line: Line
    visibility: Ratio = 0.35
    distance: Ratio = 0.04
    window_ms: Ms = 3500


class Occupancy(Vertex):
    op: Literal["occupancy"]
    zone: Polygon
    fraction: Ratio = 0.25


class Count(Vertex):
    op: Literal["count"]
    at_least: int = Field(default=1, ge=0, le=1000)
    at_most: int = Field(default=1000, ge=0, le=1000)


class Join(Vertex):
    op: Literal["all", "any", "conflict", "not"]


class Hold(Vertex):
    op: Literal["hold"]
    hits: int = Field(default=1, ge=1, le=100000)
    hold_ms: Ms


class Sequence(Vertex):
    op: Literal["sequence"]
    timeout_ms: Ms = 120000
    same_actor: bool = False
    departure_step: bool = False
    departure_hits: int = Field(default=2, ge=1, le=100)


class QualityNode(Vertex):
    op: Literal["quality"]
    reasons: list[
        Literal["dark", "bright", "blur", "obscured", "freeze", "shift", "timestamp", "decode"]
    ] = Field(default_factory=list)


class Health(Vertex):
    op: Literal["heartbeat"]


class Reading(Vertex):
    op: Literal["reading", "device"]
    point: Name


class Compare(Vertex):
    """Typed conversion from a fresh measurement to a scene predicate."""

    op: Literal["compare"]
    unit: str = Field(min_length=1, max_length=24)
    metric: Literal["value", "delta", "rate"] = "value"
    relation: Literal["gt", "ge", "lt", "le", "eq", "ne"]
    threshold: float
    max_age_ms: Ms = 0
    max_interval_ms: int = Field(default=60000, ge=1, le=86_400_000)


class StateIs(Vertex):
    op: Literal["state_is"]
    states: list[Name] = Field(min_length=1, max_length=64)
    max_age_ms: Ms = 0


class Gate(Vertex):
    """Keep track identity when conditioning it on scene-level predicates."""

    op: Literal["gate"]


class RoiResult(Vertex):
    op: Literal["roi"]
    model: Name
    label: str | None = Field(default=None, min_length=1, max_length=64)
    score: Ratio = 0.5
    text: str | None = Field(default=None, min_length=1, max_length=128)


class NativePlugin(Vertex):
    op: Literal["extension"]
    call: Invocation
    pose: Name | None = None


class CustomBehavior(Vertex):
    op: Literal["behavior"]
    behavior: Ref
    inputs: dict[Name, Name] = Field(min_length=1, max_length=16)
    params: dict[Name, Any] = Field(default_factory=dict, max_length=64)


class Inspect(Vertex):
    op: Literal["inspect"]
    prompt: Name = "scene"


Operator = Annotated[
    Objects
    | Inside
    | Cross
    | Direction
    | Stationary
    | Associate
    | Cluster
    | Attribute
    | Gesture
    | Fall
    | Climb
    | Occupancy
    | Count
    | Join
    | Hold
    | Sequence
    | QualityNode
    | Health
    | Reading
    | Compare
    | StateIs
    | Gate
    | RoiResult
    | NativePlugin
    | CustomBehavior
    | Inspect,
    Field(discriminator="op"),
]


class Binding(Strict):
    id: Name
    code: Name
    source: Name
    root: Name
    mode: Literal["alarm", "pulse", "counter", "sample", "health"] = "alarm"
    period_ms: int = Field(default=200, ge=1, le=3600000)
    hits: int = Field(default=1, ge=1, le=100000)
    hold_ms: Ms = 0
    max_gap_ms: Ms | None = None
    recover_ms: Ms = 0
    recover_hits: int = Field(default=2, ge=1, le=100000)
    cooldown_ms: Ms = 0
    repeat_ms: Ms = 0
    evidence: bool = True
    review: bool = False
    review_policy: Ref | None = None
    record: bool = False
    schedule: list[Window] = Field(default_factory=list, max_length=32)
    limits: Limits | None = None

    @model_validator(mode="after")
    def valid(self):
        if self.review_policy:
            self.review = True
        if self.max_gap_ms is None:
            self.max_gap_ms = max(300, self.period_ms * 2)
        check(self.period_ms <= self.max_gap_ms, "gap shorter than sampling interval")
        check(not self.review or self.evidence, "review requires JPEG evidence")
        check(self.limits is None or self.mode == "sample", "limits only for samples")
        check(
            not self.limits or self.limits.stale_ms >= self.period_ms,
            "stale timeout below sampling period",
        )
        return self


class Graph(Strict):
    api: Literal["aistation/v4"] = "aistation/v4"
    graph: Name
    instance: InstanceSpec | None = None
    test: bool = True
    gpu: int = Field(default=0, ge=0, le=63)
    pipeline: Pipeline = Field(default_factory=Pipeline)
    sources: list[Source] = Field(min_length=1, max_length=64)
    models: list[Placement] = Field(default_factory=list, max_length=24)
    points: list[PointConfig] = Field(default_factory=list, max_length=128)
    nodes: list[Operator] = Field(min_length=1, max_length=256)
    bindings: list[Binding] = Field(min_length=1, max_length=512)

    @model_validator(mode="after")
    def validate_graph(self):
        for group in (self.sources, self.models, self.points, self.nodes, self.bindings):
            check(len({x.id for x in group}) == len(group), "duplicate id in graph")
        check(
            len({x.ref for x in self.sources}) == len(self.sources), "a source may be decoded only once"
        )
        check(not self.pipeline.trace or self.test, "trace is only allowed in test")
        return self
