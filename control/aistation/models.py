"""Immutable engine bundle format. Only the offline packager can publish engines."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .common import Digest, Name, Strict, canonical, check, confined, hash_file, sha

Family = Literal["yolox", "yolo11", "fcos", "dfine", "xyxy", "imagenet", "simcc", "ctc"]
DETECTORS = frozenset({"yolox", "yolo11", "fcos", "dfine", "xyxy"})
FORMAT = {
    "yolox": ("bgr114-origin", "grid6"),
    "yolo11": ("rgb114-center", "xywh6"),
    "fcos": ("rgb114-center", "xywh6"),
    "dfine": ("rgb-stretch", "xyxy6"),
    "xyxy": ("rgb-stretch", "xyxy6"),
    "imagenet": ("rgb-imagenet", "logits"),
    "simcc": ("rgb-pose", "simcc"),
    "ctc": ("rgb-text", "ctc"),
}


class Recipe(Strict):
    id: Name
    version: Name
    family: Family
    source_sha: Digest
    labels: list[str] = Field(min_length=1, max_length=2048)
    threshold: float = Field(default=0.3, ge=0.01, le=1.0)
    nms: float = Field(default=0.5, gt=0, le=1.0)
    license_ref: str = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def labels_valid(self):
        check(len(self.labels) == len(set(self.labels)), "labels must be unique")
        check(
            all(0 < len(s) <= 64 and s.isprintable() and ";" not in s for s in self.labels),
            "unsafe class label",
        )
        if self.family == "simcc":
            check(len(self.labels) == 17, "expected COCO 17 keypoints")
        if self.family == "ctc":
            check(self.labels[0] == "<blank>", "CTC blank must be index 0")
        return self


class Engine(Recipe):
    abi: Literal["ais-engine/1"]
    engine_sha: Digest
    network_sha: Digest
    input: Name
    outputs: list[Name]
    width: int = Field(ge=8, le=4096)
    height: int = Field(ge=8, le=4096)
    batch: int = Field(ge=1, le=64)
    precision: Literal["fp16", "fp32"]
    preprocess: str
    decoder: str
    trt: str
    gpu: str
    sm: int
    parity: dict[str, float | int | str]

    @model_validator(mode="after")
    def contract(self):
        check(
            (self.preprocess, self.decoder) == FORMAT[self.family],
            "incompatible preprocessing or parser",
        )
        check(len(self.outputs) == (2 if self.family == "simcc" else 1), "output count")
        if self.family in DETECTORS:
            check(self.outputs == ["ais_detections"], "GPU projection is required")
        return self


def load_engine(home: Path, digest: str, verify: bool = True) -> Engine:
    check(len(digest) == 64 and all(x in "0123456789abcdef" for x in digest), "invalid artifact digest")
    base = confined(home / "artifacts", digest)
    data = confined(base, "manifest.json").read_bytes()
    result = Engine.model_validate_json(data)
    check(
        sha(data) == digest and data == canonical(result.model_dump()),
        "manifest content address mismatch",
    )
    plan = confined(base, "model.engine")
    if verify:
        check(hash_file(plan) == result.engine_sha, "engine digest mismatch")
    return result
