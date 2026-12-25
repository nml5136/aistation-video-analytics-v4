"""Export public JSON Schema and OpenAPI contracts without starting a service."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aistation.api import app_for
from aistation.assets import adapter, instance_adapter
from aistation.builder import BuildSpec
from aistation.common import atomic_file, check
from aistation.models import Engine, Recipe
from aistation.release import Approval
from aistation.reviewer import Config, Decision
from aistation.rollout import Rollout, Step
from aistation.schema import Graph

from tools.score import Labels

ROOT = Path(__file__).resolve().parents[1]


def schemas():
    values = {
        "graph": Graph,
        "rollout": Rollout,
        "rollout-step": Step,
        "recipe": Recipe,
        "engine": Engine,
        "build": BuildSpec,
        "reviewer": Config,
        "review": Decision,
        "approval": Approval,
        "labels": Labels,
    }
    result = {name + ".schema.json": spec.model_json_schema() for name, spec in values.items()}
    result["instance.schema.json"] = instance_adapter.json_schema()
    result["asset.schema.json"] = adapter.json_schema()
    result["openapi.json"] = app_for(ROOT / "state", background=False).openapi()
    return {
        name: (
            json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        ).encode()
        for name, data in result.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for name, data in schemas().items():
        path = ROOT / "contracts" / "generated" / name
        if args.check:
            check(path.is_file() and path.read_bytes() == data, "schema drift in " + name)
        else:
            atomic_file(path, data, 0o644)
        print(name)


if __name__ == "__main__":
    main()
