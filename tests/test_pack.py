import json
import os
from pathlib import Path

import pytest
from aistation.common import hash_file
from aistation.models import Recipe
from conftest import ROOT


@pytest.mark.model
@pytest.mark.parametrize(
    "recipe",
    [
        "yolox-s",
        "dfine-n",
        "yolo11n",
        "ppe-helmet-workwear-v1",
        "phone-detect-v1",
        "pose-s",
        "smoking-cls-v1",
    ],
)
def test_pinned_model_projection(tmp_path, recipe):
    from aistation.pack import convert

    path = Path(os.environ["AIS_ONNX_INDEX"])
    sources = json.loads(path.read_bytes())
    model = Path(sources[recipe])
    spec = Recipe.model_validate_json((ROOT / "profiles/models" / (recipe + ".json")).read_bytes())
    digest = hash_file(model)
    assert digest == spec.source_sha
    output = tmp_path / "graph.onnx"
    batch = 1 if spec.family in ("yolo11", "dfine") else 2
    contract, _, comparison = convert(spec, model, output, batch)
    assert contract["input"] in ("input", "images")
    assert comparison["batches"] == batch and comparison["max_error"] < 0.005
    assert hash_file(model) == digest


@pytest.mark.model
def test_family_mismatch(tmp_path):
    from aistation.pack import convert

    name = "ppe-helmet-workwear-v1"
    sources = json.loads(Path(os.environ["AIS_ONNX_INDEX"]).read_bytes())
    recipe = Recipe.model_validate_json((ROOT / "profiles/models" / (name + ".json")).read_bytes())
    wrong = recipe.model_copy(update={"family": "yolo11"})
    with pytest.raises(ValueError, match="YOLO11"):
        convert(wrong, Path(sources[name]), tmp_path / "bad.onnx", 1)
    other = recipe.model_copy(update={"labels": ["helmet"]})
    with pytest.raises(ValueError, match="class list"):
        convert(other, Path(sources[name]), tmp_path / "bad.onnx", 1)
