"""The generated CTC contract probe only understands the fixture's known segment layout.
It is intentionally neither a production OCR model nor a substitute for field labels."""

from __future__ import annotations

import numpy as np
import pytest
from aistation.common import hash_file
from aistation.journal import Journal, Scope
from aistation.models import Recipe
from test_hardware import run

from tools.panel_fixture import DIGITS, create, graph


def network(path):
    import onnx
    from onnx import TensorProto as t
    from onnx import helper as h
    from onnx import numpy_helper as nh

    # Read the 21 physical segment centres, sign and dot in the rectified field.
    # No constant strings: removing the dot must alter the returned logits.
    width, height = 168, 80
    ids = []
    for x in (55, 125, 215):
        for u, v in ((26, 6), (48, 31), (48, 80), (26, 103), (5, 80), (5, 31), (26, 55)):
            ids.append(((v + 25) // 2) * width + (u + x) // 2)
    ids.extend([40 * width + 12, 64 * width + 98])
    weights = np.zeros((len(ids), 7, 13), np.float32)
    bias = np.full((7, 13), -80, np.float32)
    for i, step in enumerate((1, 3, 6)):
        bias[step, 0] = 42
        for j, mask in enumerate(DIGITS):
            bias[step, j + 1] = 0
            for k in range(7):
                weights[i * 7 + k, step, j + 1] = 8 if mask & (1 << k) else -8
    for entry, step, symbol in ((21, 0, 11), (22, 4, 12)):
        weights[entry, step, symbol] = 12
        weights[entry, step, 0] = -12
        bias[step, symbol] = bias[step, 0] = 0
    bias[2, 0] = bias[5, 0] = 60
    layers = [
        h.make_node("Flatten", ["images"], ["f"], axis=1),
        h.make_node("Gather", ["f", "indices"], ["pixels"], axis=1),
        h.make_node("MatMul", ["pixels", "weights"], ["raw"]),
        h.make_node("Add", ["raw", "bias"], ["scores"]),
        h.make_node("Reshape", ["scores", "shape"], ["logits"]),
    ]
    arrays = {
        "indices": np.array(ids, np.int32),
        "shape": np.array([0, 7, 13], np.int64),
        "weights": weights.reshape(len(ids), -1),
        "bias": bias.flatten(),
    }
    graph = h.make_graph(
        layers,
        "physical-segments-test",
        [h.make_tensor_value_info("images", t.FLOAT, ["batch", 3, height, width])],
        [h.make_tensor_value_info("logits", t.FLOAT, ["batch", 7, 13])],
        [nh.from_array(v, k) for k, v in arrays.items()],
    )
    m = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(m)
    onnx.save(m, path)


@pytest.mark.gpu
def test_real_ctc_field_pipeline(tmp_path):
    from aistation.pack import publish

    create(tmp_path)
    path = tmp_path / "fixture.onnx"
    network(path)
    recipe = Recipe(
        id="contract-ctc",
        family="ctc",
        version="r1",
        source_sha=hash_file(path),
        threshold=0.70,
        labels=["<blank>", *list("0123456789-.")],
        license_ref="synthetic contract only",
    )
    result = publish(recipe, path, tmp_path, 2, "fp16", 0, 0, 128)
    spec = graph()
    spec["models"] = [{"id": "digits", "mode": "field", "artifact": result["artifact"]}]
    point = spec["points"][1]
    point["digital"] = {"ocr": "digits", "length": 3, "decimals": 1}
    metrics = run(tmp_path, spec)
    assert metrics["analysis"]["specialists"]["digits"]["crops"] == 5
    records = Journal(tmp_path).events(Scope("lab", True, "panel"), kind="reading")["items"]
    readings = [x["body"] for x in records if x["subject"] == point["id"]]
    assert [x.get("value") for x in readings] == [-3.2, -3.2, None, -3.2, -3.2]
    assert readings[2]["reason"] == "FIELD_LENGTH"
    assert readings[0]["raw"] == "-03.2"
