"""Offline TensorRT/DeepStream vs original ONNX CPU. Never imported by the node.

Supply a local H.264 all-IDR calibration clip and an explicit, test-only trace.
The ffmpeg software decoder and NumPy reference need not agree at the LSB with
NVDEC and nvvideoconvert. Match boxes by class and IoU. This is NOT a field AP test.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
from aistation.common import check, hash_file
from aistation.models import Recipe


def preprocess(rgb, family, size=640):
    h, w = rgb.shape[:2]
    scale = min(size / w, size / h)
    a, b = round(w * scale), round(h * scale)
    if family == "dfine":
        a = b = size
    x, y = ((size - a) // 2, (size - b) // 2) if family in ("yolo11", "fcos") else (0, 0)

    def axis(n, m):
        src = np.clip((np.arange(n, dtype=np.float32) + 0.5) * m / n - 0.5, 0, m - 1)
        lo = src.astype(np.int32)
        return lo, np.minimum(lo + 1, m - 1), src - lo

    u, v, fu = axis(a, w)
    r, s, fv = axis(b, h)
    rows = rgb[:, u, :] * (1 - fu)[None, :, None] + rgb[:, v, :] * fu[None, :, None]
    resized = np.rint(rows[r] * (1 - fv)[:, None, None] + rows[s] * fv[:, None, None])
    out = np.full((size, size, 3), 114, np.float32)
    out[y : y + b, x : x + a] = resized
    out = out[:, :, ::-1].copy() if family == "yolox" else out / 255
    return (
        np.ascontiguousarray(out.transpose(2, 0, 1)[None]),
        np.array([x, y, x, y]),
        np.array([a, b, a, b]),
    )


def iou(a, b):
    overlap = np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod()
    return float(overlap / max(1e-10, (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - overlap))


def predict(session, spec, rgb):
    data, offset, scale = preprocess(rgb, spec.family)
    if spec.family == "dfine":
        h, w = rgb.shape[:2]
        lab, box, score = session.run(
            None, {"images": data, "orig_target_sizes": np.array([[w, h]], np.int64)}
        )
        boxes = box[0] / np.array([w, h, w, h])
        classes, scores = lab[0], score[0]
    else:
        x = session.run(None, {session.get_inputs()[0].name: data})[0][0]
        if spec.family == "yolo11":
            x = x.T
        if spec.family == "yolox":
            grids = []
            for k in (8, 16, 32):
                side = 640 // k
                grid = np.indices((side, side))[::-1].reshape(2, -1).T
                grids.append(np.column_stack([grid, np.full(len(grid), k)]))
            grid = np.concatenate(grids)
            center = (x[:, :2] + grid[:, :2]) * grid[:, 2:3]
            wh = np.exp(x[:, 2:4]) * grid[:, 2:3]
            probabilities = x[:, 4:5] * x[:, 5:]
        else:
            center = x[:, :2]
            wh = x[:, 2:4]
            probabilities = x[:, 4:]
        boxes = (np.concatenate([center - wh / 2, center + wh / 2], axis=1) - offset) / scale
        classes = probabilities.argmax(1)
        scores = probabilities.max(1)
    keep = []
    for idx in np.argsort(-scores):
        if scores[idx] < spec.threshold:
            break
        label = spec.labels[int(classes[idx])]
        box = boxes[idx].clip(0, 1)
        if (box[2:] <= box[:2]).any():
            continue
        if spec.nms < 1 and any(c == label and iou(box, b) > spec.nms for c, b, _ in keep):
            continue
        keep.append((label, box, float(scores[idx])))
    return keep


def compare(
    source: Path,
    recipe: Path,
    clip: Path,
    home: Path,
    graph: str,
    model: str,
    *,
    score=0.55,
    tenant="lab",
    samples=10,
):
    spec = Recipe.model_validate_json(recipe.read_bytes())
    check(hash_file(source) == spec.source_sha, "ONNX digest")
    db = sqlite3.connect(f"file:{home / 'events.db'}?mode=ro", uri=True)
    rows = db.execute(
        """SELECT frame,facts FROM trace WHERE tenant=? AND graph=? AND test=1
        AND session=(SELECT session FROM trace WHERE tenant=? AND graph=? AND test=1 ORDER BY cursor DESC LIMIT 1)
        ORDER BY seq LIMIT ?""",
        (tenant, graph, tenant, graph, samples),
    ).fetchall()
    db.close()
    check(len(rows) == samples, "insufficient trace")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(source), opts, providers=["CPUExecutionProvider"])
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-i",
        str(clip),
        "-frames:v",
        str(samples),
        "-vf",
        "scale=in_color_matrix=bt601:out_color_matrix=bt601",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    total = hits = extra = 0
    overlaps = []
    errors = []
    for i, (frame, facts) in enumerate(rows):
        meta = json.loads(frame)
        check(
            meta["seq"] == i + 1 and meta["pts_ms"] == i * 1000, "trace is not the 1 Hz audit sequence"
        )
        w, h = meta["width"], meta["height"]
        pixels = np.frombuffer(raw, np.uint8).reshape(samples, h, w, 3)[i]
        expected = predict(sess, spec, pixels)
        actual = []
        for item in json.loads(facts)["predictions"]:
            if item["model"] != model:
                continue
            x, y, bw, bh = item["box"]
            actual.append((item["label"], np.array([x, y, x + bw, y + bh]), item["score"]))
        for label, box, conf in expected:
            if conf < score:
                continue
            total += 1
            best = max(
                ((iou(box, b), k) for k, (c, b, _) in enumerate(actual) if label == c), default=(0, None)
            )
            if best[0] < 0.5:
                continue
            hits += 1
            overlaps.append(best[0])
            errors.append(abs(conf - actual.pop(best[1])[2]))
        extra += sum(
            x[2] >= score and not any(x[0] == c and iou(x[1], b) > 0.5 for c, b, _ in expected)
            for x in actual
        )
    return {
        "id": spec.id,
        "clip_sha": hash_file(clip),
        "frames": samples,
        "reference_threshold": score,
        "reference_boxes": total,
        "matched": hits,
        "unmatched_high_gpu": int(extra),
        "median_iou": float(np.median(overlaps)) if hits else None,
        "mean_score_delta": float(np.mean(errors)) if hits else None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("onnx", type=Path)
    p.add_argument("recipe", type=Path)
    p.add_argument("clip", type=Path)
    p.add_argument("graph")
    p.add_argument("model")
    p.add_argument("--tenant", default="lab")
    p.add_argument("--home", type=Path, default=Path(os.environ.get("AIS_HOME", "state")))
    a = p.parse_args()
    print(json.dumps(compare(a.onnx, a.recipe, a.clip, a.home, a.graph, a.model, tenant=a.tenant)))
