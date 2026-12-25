"""Local, trusted ONNX import. The serving API never accepts a path or invokes TensorRT builds."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field

from .assets import ModelAsset, Ref
from .common import Name, Strict, atomic_file, canonical, check, confined, hash_file, sha
from .models import Engine, Recipe, load_engine


class Variant(Strict):
    batch: int = Field(default=1, ge=1, le=64)
    precision: Literal["fp16", "fp32"] = "fp16"
    gpu: int = Field(default=0, ge=0, le=63)
    optimization: int = Field(default=3, ge=0, le=5)
    workspace: int = Field(default=512, ge=64, le=16384)


class BuildSpec(Strict):
    recipe: Recipe
    variants: dict[Name, Variant] = Field(min_length=1, max_length=32)
    title: str = Field(min_length=1, max_length=128)
    description: str = Field(default="", max_length=1024)
    capabilities: dict[Name, Name] = Field(min_length=1, max_length=64)
    labels: dict[str, str] = Field(default_factory=dict, max_length=2048)
    dataset: Ref | None = None
    training: str = Field(default="", max_length=512)
    metrics: dict[Name, float] = Field(default_factory=dict, max_length=128)

    def asset(self, variants):
        return ModelAsset(
            id=self.recipe.id,
            version=self.recipe.version,
            variants=variants,
            build_sha=sha(canonical(self.model_dump())),
            **self.model_dump(exclude={"recipe", "variants"}),
        )


def root(cat):
    return cat.home / "model-store" / cat.scope[0] / ("test" if cat.scope[1] else "live")


def verify_archive(cat, asset):
    base = root(cat)
    data = confined(base, "builds/" + asset.build_sha + ".json").read_bytes()
    spec = BuildSpec.model_validate_json(data)
    check(
        spec.asset(asset.variants) == asset
        and sha(data) == asset.build_sha
        and spec.variants.keys() == asset.variants.keys(),
        "build archive mismatch",
    )
    check(
        hash_file(confined(base, "weights/" + spec.recipe.source_sha + ".onnx"))
        == spec.recipe.source_sha,
        "ONNX archive drift",
    )
    for name, artifact in asset.variants.items():
        manifest: Engine = load_engine(cat.home, artifact, False)
        variant = spec.variants[name]
        check(
            manifest.model_dump(include=set(Recipe.model_fields)) == spec.recipe.model_dump()
            and manifest.batch == variant.batch
            and manifest.precision == variant.precision,
            "variant does not match recipe",
        )


def archive(file: Path, path: Path, expected: str):
    check(file.is_file() and 0 < file.stat().st_size <= 2**31 - 1, "invalid ONNX size")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            copy = Path(tmp) / "model.onnx"
            with file.open("rb") as source, copy.open("xb") as sink:
                shutil.copyfileobj(source, sink, 1024 * 1024)
                sink.flush()
                os.fsync(sink.fileno())
            check(hash_file(copy) == expected, "ONNX source SHA mismatch")
            copy.chmod(0o400)
            os.replace(copy, path)
            fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    else:
        check(hash_file(file) == expected and hash_file(path) == expected, "ONNX archive drift")


def import_model(cat, spec: BuildSpec, file: Path):
    from .pack import publish

    recipe = spec.recipe
    base = root(cat)
    plan = canonical(spec.model_dump())
    digest = sha(plan)
    previous = None
    try:
        previous = cat.get("model", recipe)
    except FileNotFoundError:
        pass
    if previous:
        check(previous["definition"].get("build_sha") == digest, "asset version is immutable")
        check(hash_file(file) == recipe.source_sha, "ONNX source SHA mismatch")
        cat.validate(ModelAsset.model_validate(previous["definition"]))
        return previous
    if spec.dataset:
        cat.require("dataset", spec.dataset)
    source = base / "weights" / (recipe.source_sha + ".onnx")
    archive(file, source, recipe.source_sha)
    atomic_file(base / "builds" / (digest + ".json"), plan, 0o400)
    # Unregistered content is inert, even if one of the later builds fails.
    variants = {
        k: publish(recipe, source, cat.home, **config.model_dump())["artifact"]
        for k, config in spec.variants.items()
    }
    return cat.register(spec.asset(variants), local=True)
