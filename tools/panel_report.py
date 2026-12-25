"""Self-contained report for the bundled synthetic panel only. No browser service or JavaScript."""

from __future__ import annotations

import base64
import subprocess
from html import escape
from pathlib import Path

from aistation.common import atomic_file, check


def preview(clip, pts):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-ss",
            str(pts / 1000),
            "-i",
            clip,
            "-frames:v",
            "1",
            "-c:v",
            "mjpeg",
            "-q:v",
            "3",
            "-threads",
            "1",
            "-f",
            "image2pipe",
            "-",
        ],
        timeout=15,
    )


def observed(e):
    body = e["body"]
    if e["transition"] == "INVALID":
        return {"LOW_CONTRAST": "对比度不足", "DOT_MISSING": "小数点缺失"}.get(
            body["reason"], body["reason"]
        ), "unknown"
    if e["kind"] == "device":
        return {"GREEN": "绿灯", "RED": "红灯"}.get(body["state"], body["state"]), body["state"].lower()
    if "raw" in body:
        return body["raw"] + " °C", "normal"
    return f"{body['value']:.4f} MPa", "normal"


def render(out: Path, clip: Path, result: dict):
    events = result["events"]
    readings = [e for e in events if e["kind"] in {"reading", "device"}]
    check(all(e["test"] and e["graph"] == "panel" for e in events), "synthetic test graph only")
    decoded = result["metrics"]["sources"]["process"]["decoded"]
    sampled = result["metrics"]["analysis"]["frames"]
    reasons = sum(e["transition"] == "INVALID" for e in readings)
    steps = [
        (2000, "压力越限", "压力连续超过 0.78 MPa 满 2 秒，系统发出高限告警。", "open.jpg"),
        (4000, "双表拒读", "表盘被遮挡，数显小数点缺失。两块表均未输出数值，高限告警保留。", None),
        (
            5500,
            "灯态确认",
            "5 秒时首次检测到红灯，连续两次观测后确认变化。两块仪表此刻均未到采样时间。",
            "indicator.jpg",
        ),
        (7000, "告警恢复", "表盘再次可读后，压力连续 2 秒处于恢复区间，系统关闭高限告警。", None),
    ]
    keys = [("PI-101", "压力指针表"), ("TI-102", "温度数显仪"), ("HL-103", "设备指示灯")]
    panels = []
    selectors = []
    for index, (pts, title, desc, jpeg) in enumerate(steps):
        data = (out / jpeg).read_bytes() if jpeg else preview(clip, pts)
        check(data.startswith(b"\xff\xd8"), "missing demo image")
        encoded = base64.b64encode(data).decode("ascii")
        selected = [e for e in readings if e["frame"]["pts_ms"] == pts]
        rows = []
        for key, label in keys:
            e = next((e for e in selected if e["subject"] == key), None)
            value, css = observed(e) if e else ("未采样", "muted")
            rows.append(
                f'<div class="row"><span>{label} <small>{key}</small></span><b class="{escape(css)}">{escape(value)}</b></div>'
            )
        name = "事件原始截图" if jpeg else "合成视频对应帧"
        tag = f"{pts / 1000:g} s"
        checked = " checked" if index == 0 else ""
        selectors.append(
            f'<input type="radio" name="time" id="time{index}"{checked}><label for="time{index}"><span>{tag}</span> {title}</label>'
        )
        panels.append(f"""<section id="step{index}"><figure><img width="960" height="540" src="data:image/jpeg;base64,{encoded}" alt="{tag} {title}"><figcaption>{name} · 媒体时间 {tag}</figcaption></figure>
        <article><h2>{title}</h2><p>{desc}</p>{"".join(rows)}</article></section>""")
    cadence = []
    for key, label in keys:
        marks = []
        for t in range(0, 10000, 500):
            e = next((e for e in readings if e["subject"] == key and e["frame"]["pts_ms"] == t), None)
            value, css = observed(e) if e else ("未采样", "empty")
            mark = "×" if css == "unknown" else ""
            marks.append(f'<i class="{escape(css)}" title="{t / 1000:g} s · {escape(value)}">{mark}</i>')
        cadence.append(f'<div class="timeline"><strong>{key}</strong>{"".join(marks)}</div>')
    axis = "".join(f"<span>{i // 2 if i % 2 == 0 else ''}</span>" for i in range(20))
    style = "".join(f"#time{i}:checked~#step{i}{{display:grid}}" for i in range(len(steps)))
    template = Path(__file__).with_name("panel_report.html").read_text()
    result = (
        template.replace("@steps@", style)
        .replace("@nav@", "".join(selectors))
        .replace("@panels@", "".join(panels))
        .replace("@axis@", axis)
        .replace("@cadence@", "".join(cadence))
    )
    summary = f"硬解 {decoded} 帧　分析 {sampled} 帧　采样 {len(readings)} 次　拒读 {reasons} 次"
    atomic_file(out / "index.html", result.replace("@summary@", summary).encode())
