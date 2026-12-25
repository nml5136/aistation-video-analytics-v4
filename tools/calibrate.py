"""Offline registration anchors from a local reference frame. Does not create an approval."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from aistation.common import atomic_file, canonical, check, identifier, sha
from aistation.presets import read_mapping
from aistation.schema import Graph, PointConfig
from PIL import Image


def rectify(im: Image.Image, p: PointConfig):
    # Match inverse_map in native/src/instrument.cpp. Camera quad coordinates
    # span 0..W-1 and ROI boxes span 0..W in the rectified coordinate system.
    width, height = p.width, p.height
    src = np.array(p.quad) * [im.width - 1, im.height - 1]
    dst = [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]
    matrix = []
    targets = []
    for (u, v), (x, y) in zip(dst, src, strict=True):
        matrix.extend([[u, v, 1, 0, 0, 0, -x * u, -x * v], [0, 0, 0, u, v, 1, -y * u, -y * v]])
        targets.extend([x, y])
    m = np.linalg.solve(matrix, targets)
    v, u = np.indices((height, width))
    z = m[6] * u + m[7] * v + 1
    check(np.all(z > 1e-7), "singular perspective")
    x = np.clip((m[0] * u + m[1] * v + m[2]) / z, 0, im.width - 1)
    y = np.clip((m[3] * u + m[4] * v + m[5]) / z, 0, im.height - 1)
    x0, y0 = x.astype(int), y.astype(int)
    x1, y1 = np.minimum(x0 + 1, im.width - 1), np.minimum(y0 + 1, im.height - 1)
    q = np.asarray(im.convert("L"))
    a, b = x - x0, y - y0
    gray = (1 - b) * ((1 - a) * q[y0, x0] + a * q[y0, x1]) + b * ((1 - a) * q[y1, x0] + a * q[y1, x1])
    return Image.fromarray(np.rint(gray).astype(np.uint8))


def sample(im: Image.Image, p: PointConfig, boxes: list[list[int]], version: str):
    check(len(boxes) >= 2, "two or more fixed landmarks required")
    check(p.version != version, "assign a new version to this calibration")
    field = rectify(im, p)
    entries = []
    for coords in boxes:
        check(len(coords) == 4, "expected x,y,width,height in rectified pixels")
        x, y, w, h = coords
        check(
            min(x, y) >= 0 and min(w, h) >= 12 and x + w <= p.width and y + h <= p.height,
            "landmark outside ROI or too small",
        )
        crop = field.crop((x, y, x + w, y + h)).resize((12, 12), Image.Resampling.BILINEAR)
        entries.append(
            {
                "box": [x / p.width, y / p.height, w / p.width, h / p.height],
                "pixels": list(crop.tobytes()),
            }
        )
    return PointConfig.model_validate(
        p.model_dump() | {"version": identifier(version), "anchors": entries}
    )


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("point")
    parser.add_argument("version")
    parser.add_argument("--box", action="append", required=True, metavar="X,Y,W,H")
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    check(not a.out.exists(), "choose a new output path")
    spec = Graph.model_validate(read_mapping(a.graph))
    points = {p.id: i for i, p in enumerate(spec.points)}
    check(a.point in points, "point not in graph")
    i = points[a.point]
    with Image.open(a.image) as im:
        point = sample(im, spec.points[i], [[int(v) for v in s.split(",")] for s in a.box], a.version)
    spec.points[i] = point
    atomic_file(a.out, canonical(spec.model_dump()))
    print(
        json.dumps(
            {
                "point": a.point,
                "version": a.version,
                "anchors": len(point.anchors),
                "digest": sha(canonical(point.model_dump())),
                "approval": False,
            }
        )
    )


if __name__ == "__main__":
    main()
