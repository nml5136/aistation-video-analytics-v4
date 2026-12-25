"""Offline, trusted ONNX -> validated TensorRT engine. Never loaded by the serving process."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from .common import atomic_file, canonical, check, hash_file, sha
from .models import DETECTORS, FORMAT, Engine, Recipe

# The three Reshape constants are specific to this pinned export. No generic
# "make dynamic" trick is safe for arbitrary models.
YOLOX_S = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"


def dims(spec):
    return [d.dim_value if d.HasField("dim_value") else -1 for d in spec.type.tensor_type.shape.dim]


def dynamic_yolox(graph):
    constants = {n.input[1] for n in graph.node if n.op_type == "Reshape"}
    check(constants == {"857", "865", "873"}, "unexpected pinned YOLOX reshape graph")
    for init in graph.initializer:
        if init.name in constants:
            check(nh.to_array(init).tolist() == [1, 85, -1], "unexpected reshape constant")
            init.CopyFrom(nh.from_array(np.array([0, 85, -1], np.int64), init.name))
            constants.remove(init.name)
    check(not constants, "missing reshape constant")
    del graph.value_info[:]
    for spec in [graph.input[0], graph.output[0]]:
        spec.type.tensor_type.shape.dim[0].dim_param = "batch"


def project(model, recipe: Recipe, batch: int):
    """Reduce class scores on GPU. [B,N,6] = four box values, probability, class ID.
    Exact original row order is retained. NMS is per class after projection.
    """
    fam = recipe.family
    g = model.graph
    nclass = len(recipe.labels)
    image = g.input[0]
    check(image.type.tensor_type.elem_type == T.FLOAT, "float32 NCHW image required")
    b, c, height, width = dims(image)
    check(
        c == 3 and 8 <= min(width, height) and max(width, height) <= 4096,
        "fixed 3-channel geometry required",
    )
    check(b in (-1, 1), "source batch must be symbolic or one")
    check(len(g.input) == (2 if fam == "dfine" else 1), "wrong number of inputs")
    if b == 1 and batch > 1:
        check(
            fam == "yolox" and recipe.source_sha == YOLOX_S,
            "static engine requires --batch 1 or a dynamic training export",
        )
        dynamic_yolox(g)
        b = -1
    op = next(p.version for p in model.opset_import if not p.domain)
    check(op >= 11, "opset >= 11 required")
    outputs = list(g.output)
    cols = [dims(x) for x in outputs]

    def init(name, values):
        g.initializer.append(nh.from_array(np.array(values, dtype=np.int64), name))
        return name

    def node(kind, args, name, **kw):
        x = "ais_" + name
        g.node.append(h.make_node(kind, args, [x], name=x, **kw))
        return x

    def split(x, first, last, name):
        return node(
            "Slice",
            [
                x,
                init("ais_start" + name, [first]),
                init("ais_end" + name, [last]),
                init("ais_dim" + name, [2]),
            ],
            name,
        )

    def col(name):
        args = [name]
        if op >= 13:
            return node("Unsqueeze", args + [init("ais_axes" + name, [2])], "column" + name)
        return node("Unsqueeze", args, "column" + name, axes=[2])

    if fam == "dfine":
        size = g.input[1]
        check(
            size.name == "orig_target_sizes"
            and dims(size) == [1, 2]
            and size.type.tensor_type.elem_type == T.INT64,
            "D-FINE contract requires the wh int64 [1,2] static export",
        )
        check(
            [x.name for x in outputs] == ["labels", "boxes", "scores"]
            and len(cols[0]) == 2
            and cols[1] == cols[0] + [4]
            and cols[0] == cols[2],
            "D-FINE output contract",
        )
        # Original coordinates would be unscaled twice by DeepStream. Fix the
        # D-FINE reference to network dimensions and unproject once via ROI meta.
        init(size.name, [[width, height]])
        del g.input[1]
        box = "boxes"
        score = col("scores")
        label = node("Cast", [col("labels")], "label", to=T.FLOAT)
        n = cols[0][1]
    elif fam == "xyxy":
        # Family-independent detector ABI. Export at network pixel scale, RGB [0,1].
        check(
            len(cols) == 1
            and len(cols[0]) == 3
            and cols[0][0] == b
            and 1 <= cols[0][1] <= 131072
            and cols[0][2] == 6
            and outputs[0].type.tensor_type.elem_type == T.FLOAT,
            "xyxy requires float32 [B,N,6] and fixed candidate count",
        )
        if outputs[0].name != "ais_detections":
            node("Identity", [outputs[0].name], "detections")
            g.output[0].name = "ais_detections"
    elif fam in DETECTORS:
        check(
            len(cols) == 1 and len(cols[0]) == 3 and outputs[0].type.tensor_type.elem_type == T.FLOAT,
            "detector output must have rank 3",
        )
        x = outputs[0].name
        _, n, k = cols[0]
        if fam == "yolo11":
            check(n == nclass + 4, "YOLO11 requires [B,4+C,N], use fcos for row-major FCOS exports")
            x = node("Transpose", [x], "rows", perm=[0, 2, 1])
            n, k = k, n
        prefix = 5 if fam == "yolox" else 4
        check(k == nclass + prefix, "class list disagrees with output layout")
        if fam == "yolox":
            check(
                width % 32 == height % 32 == 0
                and n == sum((width // s) * (height // s) for s in (8, 16, 32)),
                "unexpected YOLOX grid",
            )
        box = split(x, 0, 4, "box")
        scores = split(x, prefix, k, "scores")
        # TopK=1 avoids host copies of dense 80-class tensors. ONNX requires
        # int64 indices, and most detectors have fewer than 1000 categories.
        g.node.append(
            h.make_node(
                "TopK",
                [scores, init("ais_top1", [1])],
                ["ais_prob", "ais_index"],
                axis=2,
                largest=1,
                sorted=1,
            )
        )
        score = "ais_prob"
        if fam == "yolox":
            score = node("Mul", [score, split(x, 4, 5, "obj")], "combined")
        label = node("Cast", ["ais_index"], "label", to=T.FLOAT)
    elif fam == "imagenet":
        check(len(cols) == 1 and cols[0][1:] == [nclass], "classification logits contract")
    elif fam == "simcc":
        check(
            len(cols) == 2
            and [x.name for x in outputs] == ["simcc_x", "simcc_y"]
            and all(
                len(s) == 3 and s[1] in (-1, 17) and s[2] == k * 2 for s, k in zip(cols, (width, height))
            ),
            "SimCC x/y contract",
        )
    elif fam == "ctc":
        check(
            len(cols) == 1 and len(cols[0]) == 3 and cols[0][2] == nclass, "OCR logits [B,T,C] required"
        )
    if fam in DETECTORS and fam != "xyxy":
        out = node("Concat", [box, score, label], "detections", axis=2)
        del g.output[:]
        g.output.append(
            h.make_tensor_value_info(
                out, T.FLOAT, ["batch" if b == -1 else 1, "rows" if n == -1 else n, 6]
            )
        )
    check(all(x.type.tensor_type.elem_type == T.FLOAT for x in g.output), "outputs must be float32")
    onnx.checker.check_model(model)
    return {
        "width": width,
        "height": height,
        "input": image.name,
        "outputs": [x.name for x in g.output],
    }, b


def parity(source: Path, converted: Path, recipe: Recipe, batch: int, spec: dict) -> dict:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    count = min(batch, 2)
    # Never compare repeated copies of one frame. This also catches accidental
    # collapsing or transposition of the time/stream dimension.
    data = np.random.default_rng(4271).random(
        (count, 3, spec["height"], spec["width"]), dtype=np.float32
    )
    if recipe.family == "yolox":
        data *= 255
    if count > 1:
        data[1] *= 0.2

    def run(path, inputs):
        sess = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        return [sess.run(None, item) for item in inputs]

    args = [{spec["input"]: x[None, ...]} for x in data]
    if recipe.family == "dfine":
        args[0]["orig_target_sizes"] = np.array([[spec["width"], spec["height"]]], np.int64)
    raw = run(source, args)
    actual = run(converted, [{spec["input"]: data}])[0]
    expected = [np.concatenate(out, axis=0) for out in zip(*raw, strict=True)]
    if recipe.family == "dfine":
        labels, boxes, scores = expected
        expected = [np.concatenate([boxes, scores[..., None], labels[..., None]], 2)]
    elif recipe.family == "xyxy":
        rows = expected[0]
        scores, classes = rows[..., 4], rows[..., 5]
        check(((scores >= 0) & (scores <= 1)).all(), "xyxy probability out of range")
        check(
            ((classes == np.floor(classes)) & (classes >= 0) & (classes < len(recipe.labels))).all(),
            "xyxy class index",
        )
        selected = rows[scores >= recipe.threshold]
        check(
            ((selected[:, 2] > selected[:, 0]) & (selected[:, 3] > selected[:, 1])).all(),
            "xyxy corners inverted",
        )
    elif recipe.family in DETECTORS:
        x = expected[0]
        if recipe.family == "yolo11":
            x = x.transpose(0, 2, 1)
        c = x[..., 5:] if recipe.family == "yolox" else x[..., 4:]
        scores = c.max(2, keepdims=True)
        if recipe.family == "yolox":
            scores *= x[..., 4:5]
        expected = [np.concatenate([x[..., :4], scores, c.argmax(2)[..., None]], 2)]
    max_error = 0.0
    for old, new in zip(expected, actual, strict=True):
        check(
            old.shape == new.shape and np.isfinite(old).all() and np.isfinite(new).all(),
            "non-finite or shape drift",
        )
        if recipe.family in DETECTORS:
            keep = np.maximum(old[..., 4], new[..., 4]) >= recipe.threshold
            check((old[..., 5][keep] == new[..., 5][keep]).all(), "class drift above threshold")
            old = old[..., :5]
            new = new[..., :5]
        max_error = max(max_error, float(np.max(np.abs(old - new))))
        np.testing.assert_allclose(
            old, new, rtol=3e-4, atol=0.0005, err_msg="projection/batching parity"
        )
    return {"batches": count, "max_error": max_error, "reference": "onnx-cpu-vs-projected-onnx-cpu"}


def convert(recipe: Recipe, source: Path, converted: Path, batch: int):
    check(1 <= batch <= 64, "invalid batch")
    check(hash_file(source) == recipe.source_sha, "ONNX source SHA mismatch")
    m = onnx.load(source, load_external_data=False)
    check(not any(t.data_location == T.EXTERNAL for t in m.graph.initializer), "inline tensors required")
    spec, original_batch = project(m, recipe, batch)
    onnx.save(m, converted)
    del m
    comparison = parity(source, converted, recipe, batch, spec)
    return spec, original_batch, comparison


def publish(
    recipe: Recipe,
    source: Path,
    home: Path,
    batch: int,
    precision: str,
    gpu: int,
    optimization: int,
    workspace: int,
    dry_run: bool = False,
):
    base = home / "artifacts"
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=base, prefix=".pack-") as tmp:
        folder = Path(tmp)
        converted = folder / "network.onnx"
        spec, b, comparison = convert(recipe, source, converted, batch)
        if dry_run:
            return {**spec, "parity": comparison, "network_sha": hash_file(converted)}
        check(0 <= optimization <= 5 and 64 <= workspace <= 16384, "invalid TensorRT limits")
        tool = shutil.which("trtexec")
        check(bool(tool), "trtexec is required in PATH")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        device = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu}", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip()
        name, compute = device.rsplit(", ", 1)
        target = folder / "bundle"
        target.mkdir()
        engine = target / "model.engine"
        log = target / "build.log"
        command = [
            tool,
            f"--onnx={converted}",
            f"--saveEngine={engine}",
            "--skipInference",
            "--noTF32",
            f"--builderOptimizationLevel={optimization}",
            f"--memPoolSize=workspace:{workspace}M",
        ]
        if precision == "fp16":
            command.append("--fp16")
        if b == -1:
            for mode, n in (("min", 1), ("opt", min(4, batch)), ("max", batch)):
                command.append(f"--{mode}Shapes={spec['input']}:{n}x3x{spec['height']}x{spec['width']}")
        with log.open("wb") as stream:
            result = subprocess.run(
                command, check=False, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=3600
            )
        info = log.read_text(errors="replace")
        if result.returncode or not engine.is_file():
            dest = home / "logs" / f"failed-{recipe.id}-{recipe.source_sha[:12]}.log"
            atomic_file(dest, log.read_bytes())
            raise RuntimeError(f"TensorRT build failed, see {dest}\n{info[-1000:]}")
        version = re.search(r"TensorRT v(\d+)", info)
        check(bool(version) and version.group(1) == "101600", "require TensorRT 10.16.0")
        pre, decoder = FORMAT[recipe.family]
        manifest = Engine(
            **recipe.model_dump(),
            abi="ais-engine/1",
            **spec,
            network_sha=hash_file(converted),
            engine_sha=hash_file(engine),
            precision=precision,
            batch=batch,
            gpu=name,
            trt="10.16.0",
            sm=int(compute.replace(".", "")),
            preprocess=pre,
            decoder=decoder,
            parity=comparison,
        )
        data = canonical(manifest.model_dump())
        digest = sha(data)
        atomic_file(target / "manifest.json", data)
        if not (base / digest).exists():
            target.rename(base / digest)
        else:
            from .models import load_engine

            load_engine(home, digest)
        return {
            "id": recipe.id,
            "artifact": digest,
            "parity": comparison,
            "batch": batch,
            "precision": precision,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recipe", type=Path)
    p.add_argument("onnx", type=Path)
    p.add_argument("--home", type=Path, default=Path(os.getenv("AIS_HOME", "state")))
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    p.add_argument("--optimization", type=int, default=3)
    p.add_argument("--workspace", type=int, default=512)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    recipe = Recipe.model_validate_json(a.recipe.read_bytes())
    print(
        json.dumps(
            publish(
                recipe,
                a.onnx.resolve(),
                a.home.resolve(),
                a.batch,
                a.precision,
                a.gpu,
                a.optimization,
                a.workspace,
                a.dry_run,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
