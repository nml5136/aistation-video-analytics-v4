"""Deterministic H.264 calibration target. All marks drawn from dimensions, no field data."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

from aistation.compiler import compile_graph, register_source
from aistation.schema import Graph
from PIL import Image, ImageDraw

W, H = 960, 540
DIGITS = (0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F)


def quad(x, y, w, h):
    return [
        [u / (W - 1), v / (H - 1)]
        for u, v in ((x, y), (x + w - 1, y), (x + w - 1, y + h - 1), (x, y + h - 1))
    ]


def digit(draw, x, y, num):
    color = (244, 244, 244)
    for i, (a, b, c, d) in enumerate(
        (
            (9, 1, 44, 12),
            (44, 13, 53, 49),
            (44, 61, 53, 98),
            (9, 98, 44, 109),
            (0, 61, 9, 98),
            (0, 13, 9, 49),
            (9, 50, 44, 60),
        )
    ):
        if DIGITS[num] & (1 << i):
            draw.rectangle((x + a, y + b, x + c, y + d), fill=color)


def target(second):
    im = Image.new("RGB", (W, H), (83, 97, 110))
    draw = ImageDraw.Draw(im)
    for y in [55, 390]:
        draw.line((35, y, 920, y), fill=(188, 201, 204), width=4)
    for x in [30, 378, 421, 903]:
        draw.line((x, 30, x, 490), fill=(24, 37, 46), width=6)
    draw.rectangle((80, 100, 335, 355), fill="white")
    draw.ellipse((98, 118, 318, 338), outline="black", width=4)
    for i in range(-45, 46, 5):
        t = math.radians(i)
        draw.line(
            (
                208 + 91 * math.cos(t),
                228 + 91 * math.sin(t),
                208 + 101 * math.cos(t),
                228 + 101 * math.sin(t),
            ),
            fill="black",
            width=2,
        )
    angle = math.radians(0 if second < 5 else -22.5)
    draw.ellipse((201, 221, 215, 235), fill="black")
    draw.line((208, 228, 208 + 85 * math.cos(angle), 228 + 85 * math.sin(angle)), fill="black", width=5)
    if second in (3, 4):
        draw.rectangle((80, 100, 335, 355), fill=(19, 20, 20))
    draw.rectangle((464, 150, 799, 309), fill=(10, 10, 10))
    for x, num in [(55, 0), (125, 3), (215, 2)]:
        digit(draw, 464 + x, 175, num)
    draw.rectangle((478, 226, 500, 233), fill="white")
    if second != 4:
        draw.rectangle((657, 275, 665, 283), fill="white")
    draw.rectangle((480, 332, 527, 379), fill=(18, 195, 40) if second < 5 else (214, 25, 9))
    return im


def video(path):
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-video_size",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-framerate",
        "10",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-g",
        "10",
        "-bf",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "14",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as job:
        for t in range(10):
            pixels = target(t).tobytes()
            for _ in range(10):
                job.stdin.write(pixels)
        job.stdin.close()
        if job.wait():
            raise RuntimeError("ffmpeg fixture failed")


def graph():
    def norm(x, y, w, h):
        return [x / 336, y / 160, w / 336, h / 160]

    return {
        "graph": "panel",
        "test": True,
        "pipeline": {"tracker": "off", "trace": True},
        "sources": [{"id": "process", "ref": "panel-fixture", "quality": {"static": True}}],
        "points": [
            {
                "id": "PI-101",
                "version": "r1",
                "source": "process",
                "kind": "analog",
                "quad": quad(80, 100, 256, 256),
                "width": 256,
                "height": 256,
                "unit": "MPa",
                "minimum": 0,
                "maximum": 1.6,
                "analog": {"ticks": [[315, 0], [45, 1.6]]},
            },
            {
                "id": "TI-102",
                "version": "r1",
                "source": "process",
                "kind": "digital",
                "quad": quad(464, 150, 336, 160),
                "width": 336,
                "height": 160,
                "unit": "degC",
                "minimum": -50,
                "maximum": 100,
                "digital": {
                    "digits": [norm(x, 25, 54, 110) for x in (55, 125, 215)],
                    "sign": norm(14, 76, 23, 8),
                    "dot": norm(193, 125, 9, 9),
                    "decimals": 1,
                },
            },
            {
                "id": "HL-103",
                "version": "r1",
                "source": "process",
                "kind": "lamp",
                "quad": quad(480, 332, 48, 48),
                "width": 48,
                "height": 48,
                "unit": "",
                "device": {"area": [0.15, 0.15, 0.7, 0.7]},
            },
        ],
        "nodes": [
            {"id": "dial", "op": "reading", "point": "PI-101"},
            {"id": "display", "op": "reading", "point": "TI-102"},
            {"id": "light", "op": "device", "point": "HL-103"},
        ],
        "bindings": [
            {
                "id": "pressure",
                "code": "I01",
                "source": "process",
                "root": "dial",
                "mode": "sample",
                "period_ms": 1000,
                "hold_ms": 2000,
                "recover_ms": 2000,
                "max_gap_ms": 2000,
                "limits": {"high": 0.78, "hysteresis": 0.05},
            },
            {
                "id": "temperature",
                "code": "I02",
                "source": "process",
                "root": "display",
                "mode": "sample",
                "period_ms": 2000,
            },
            {
                "id": "indicator",
                "code": "X10",
                "source": "process",
                "root": "light",
                "mode": "sample",
                "period_ms": 500,
                "hits": 2,
            },
        ],
    }


def create(home: Path, tenant: str = "lab"):
    path = home / "fixtures"
    path.mkdir(parents=True, exist_ok=True)
    clip = path / "calibration.mp4"
    video(clip)
    register_source(home, tenant, "panel-fixture", clip.resolve().as_uri(), True, replace=True)
    spec = graph()
    data, _ = compile_graph(Graph.model_validate(spec), home, tenant, 1)
    (home / "panel.json").write_bytes(data)
    (home / "panel-graph.json").write_text(json.dumps(spec, indent=2))
    return clip


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--home", type=Path, default=Path(os.getenv("AIS_HOME", "state")))
    p.add_argument("--tenant", default="lab")
    a = p.parse_args()
    print(create(a.home.resolve(), a.tenant))
