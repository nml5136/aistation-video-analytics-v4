"""Offline, one-replay scoring. No truth, threshold fitting or release decisions in the worker.

Input is a frozen annotation document and a separate journal export. Matching
is by media time within a declared source/binding/subject/direction/transition.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from aistation.common import Name, Strict, atomic_file, canonical, check, hash_file
from pydantic import Field, model_validator


class When(Strict):
    id: Name
    pts_ms: int = Field(ge=0)


class EventSeries(Strict):
    source: Name
    binding: Name
    code: Name
    kind: Name = "alarm"
    transition: Literal["OPEN", "PULSE", "CHANGE", "INCREMENT", "FLASH_START", "FLASH_END"] = "OPEN"
    direction: str = ""
    subject: str | None = None
    tolerance_ms: int = Field(ge=0, le=10000)
    confirm_ms: int = Field(ge=0, default=0)
    negative_clips: list[Name] = Field(default_factory=list)
    effective_seconds: float | None = Field(default=None, gt=0)
    truth: list[When]

    @model_validator(mode="after")
    def unique(self):
        ids = {r.id for r in self.truth}
        check(len(ids) == len(self.truth), "duplicate event truth")
        check(
            len(self.negative_clips) == len(set(self.negative_clips))
            and not ids.intersection(self.negative_clips),
            "invalid negative clips",
        )
        return self


class Reading(When):
    value: float | None = None
    raw: str | None = None


class MeterSeries(Strict):
    source: Name
    binding: Name
    point: Name
    serial: Name
    version: Name
    unit: str
    kind: Literal["analog", "digital"]
    span: float | None = Field(gt=0, default=None)
    scale: float = Field(default=1, gt=0)
    truth: list[Reading] = Field(min_length=1)

    @model_validator(mode="after")
    def valid(self):
        check(len({r.pts_ms for r in self.truth}) == len(self.truth), "duplicate meter observation")
        if self.kind == "analog":
            check(self.span is not None, "missing dial span")
        else:
            for row in self.truth:
                if row.value is None:
                    check(row.raw is None, "unreadable sample cannot have text")
                    continue
                try:
                    check(
                        row.raw is not None
                        and Decimal(row.raw) * Decimal(str(self.scale)) == Decimal(str(row.value)),
                        "field text and scaled truth disagree",
                    )
                except InvalidOperation as exc:
                    raise ValueError("invalid digital text") from exc
        return self


class Labels(Strict):
    graph: Name
    revision: int = Field(ge=1)
    basis: Literal["synthetic", "development", "blind"]
    events: list[EventSeries] = Field(default_factory=list)
    meters: list[MeterSeries] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid(self):
        check(self.events or self.meters, "empty annotation scope")
        check(
            len({(x.source, x.binding) for x in self.meters}) == len(self.meters),
            "ambiguous meter series",
        )
        check(
            len({(x.source, x.serial, x.point) for x in self.meters}) == len(self.meters),
            "duplicate meter/field",
        )
        all_ids = [r.id for s in self.meters for r in s.truth]
        check(len(all_ids) == len(set(all_ids)), "duplicate sample ID")
        keys = set()
        for s in self.events:
            key = (s.source, s.binding, s.code, s.kind, s.transition, s.direction, s.subject)
            check(key not in keys, "duplicate event series")
            keys.add(key)
        return self


def quantile(values, q):
    if not values:
        return None
    return sorted(values)[math.ceil(len(values) * q) - 1]


def wilson(hits, n):
    if not n:
        return None
    p = hits / n
    z = 1.959963984540054
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    width = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return [max(0, mid - width), min(1, mid + width)]


def pair(truth, actual, tolerance):
    """Maximum-cardinality, minimum absolute-time-cost monotone assignment.

    Inside a group all windows are the same size. Uncrossing any crossing
    pair preserves feasibility and cannot increase total absolute error.
    Store only two rows of costs and one byte per decision for reconstruction.
    """
    a = sorted(truth)
    b = sorted(actual)
    n, m = len(a), len(b)
    check(n * m <= 10_000_000, "split dense labels into independent replay windows")
    decisions = [bytearray(m) for _ in range(n)]
    prev = [(0, 0)] * (m + 1)
    for i in range(n - 1, -1, -1):
        curr = [(0, 0)] * (m + 1)
        for j in range(m - 1, -1, -1):
            best, choice = (curr[j + 1], 1) if curr[j + 1] >= prev[j] else (prev[j], 2)
            delta = abs(a[i][0] - b[j][0])
            if delta <= tolerance:
                matched, cost = prev[j + 1]
                score = (matched + 1, cost - delta)
                if score >= best:
                    best, choice = score, 3
            curr[j] = best
            decisions[i][j] = choice
        prev = curr
    matches = []
    i = j = 0
    while i < n and j < m:
        choice = decisions[i][j]
        if choice == 3:
            matches.append({"truth": a[i][1], "event": b[j][1], "delta_ms": b[j][0] - a[i][0]})
        i += choice != 1
        j += choice != 2
    return matches


def series_score(s, actual):
    expected = [(r.pts_ms + s.confirm_ms, r.id) for r in s.truth]
    matches = pair(expected, actual, s.tolerance_ms)
    t = len(matches)
    n, m = len(expected), len(actual)
    fp = m - t
    eligible = n >= 20 and len(s.negative_clips) >= 20 and m > 0
    p = t / m if m else None
    r = t / n if n else None
    return {
        "source": s.source,
        "code": s.code,
        "binding": s.binding,
        "direction": s.direction,
        "subject": s.subject,
        "kind": s.kind,
        "transition": s.transition,
        "tp": t,
        "fp": fp,
        "fn": n - t,
        "precision": p,
        "recall": r,
        "precision_ci95": wilson(t, m),
        "recall_ci95": wilson(t, n),
        "negative_clips": len(s.negative_clips),
        "fp_per_channel_day": None if not s.effective_seconds else fp * 86400 / s.effective_seconds,
        "absolute_timing_p95_ms": quantile([abs(x["delta_ms"]) for x in matches], 0.95),
        "pairs": matches,
        "missed": sorted({x[1] for x in expected} - {x["truth"] for x in matches}),
        "unmatched": sorted({x[1] for x in actual} - {x["event"] for x in matches}),
        "metric": "INSUFFICIENT" if not eligible else ("PASS" if p >= 0.90 and r >= 0.90 else "FAIL"),
    }


def meter_scores(groups):
    if not groups:
        return {}
    kind = groups[0][0].kind
    n = blind = good = correct = missed = 0
    errors = []
    rejected = []
    faults = []
    for s, records in groups:
        observed = {}
        for ev in records:
            t = ev["frame"]["pts_ms"]
            if t in observed:
                faults.append({"event": ev["id"], "reason": "DUPLICATE"})
            else:
                observed[t] = ev
        for row in s.truth:
            n += row.value is not None
            blind += row.value is None
            ev = observed.pop(row.pts_ms, None)
            if ev is None:
                missed += 1
                faults.append({"sample": row.id, "reason": "NO_SAMPLE"})
                continue
            b = ev["body"]
            if (
                ev["subject"] != s.point
                or b.get("point") != s.point
                or b.get("calibration") != s.version
                or b.get("type") != s.kind
                or b.get("unit") != s.unit
            ):
                faults.append({"sample": row.id, "reason": "IDENTITY_OR_UNIT"})
                continue
            valid = b.get("valid") is True
            if not valid:
                rejected.append(row.id)
                if "value" in b or ev["transition"] != "INVALID" or b.get("quality") != "INVALID":
                    faults.append({"sample": row.id, "reason": "INVALID_WITH_VALUE_OR_BAD_QUALITY"})
                continue
            value = b.get("value")
            if (
                ev["transition"] != "GOOD"
                or b.get("quality") != "GOOD"
                or type(value) not in (int, float)
                or not math.isfinite(value)
            ):
                faults.append({"sample": row.id, "reason": "BAD_GOOD"})
                continue
            if row.value is None:
                faults.append({"sample": row.id, "reason": "FALSE_ACCEPT"})
                continue
            good += 1
            if kind == "analog":
                errors.append(abs(value - row.value) / s.span)
            elif b.get("raw") == row.raw and math.isclose(
                value, row.value, rel_tol=1e-10, abs_tol=1e-10
            ):
                correct += 1
            else:
                faults.append({"sample": row.id, "reason": "WRONG_FIELD"})
        faults.extend({"event": ev["id"], "reason": "EXTRA_SAMPLE"} for ev in observed.values())
    physical = len({s.serial for s, _ in groups})
    coverage = good / n if n else None
    p95 = quantile(errors, 0.95)
    eligible = physical >= 3 and n >= 100 and blind >= 20
    hit = (
        (good and coverage >= 0.90 and p95 <= 0.02) if kind == "analog" else (n and correct / n >= 0.95)
    )
    metric = "FAIL" if faults or (eligible and not hit) else ("PASS" if eligible else "INSUFFICIENT")
    return {
        "metric": metric,
        "instruments": physical,
        "readable": n,
        "unreadable": blind,
        "good_readable": good,
        "coverage": coverage,
        "exact_field": correct / n if kind == "digital" and n else None,
        "p95_span_error": p95,
        "max_span_error": max(errors) if errors else None,
        "missing": missed,
        "rejected": rejected,
        "faults": faults,
    }


def score(labels: Labels, events: list[dict]):
    rows = {}
    sessions = defaultdict(set)
    for e in events:
        check(
            e["graph"] == labels.graph and e["revision"] == labels.revision and e["test"] is True,
            "wrong or mixed replay scope",
        )
        ident = e["id"]
        if ident in rows:
            check(rows[ident] == e, "event ID collision")
            continue
        rows[ident] = e
        if e["kind"] not in ("stream", "stale"):
            sessions[e["frame"]["source"]].add(e["frame"]["session"])
    check(
        all(len(s) <= 1 for s in sessions.values()),
        "split reconnected sources into separate annotations",
    )
    targets = [[] for _ in labels.events]
    meters = defaultdict(list)
    for e in rows.values():
        source = e["frame"]["source"]
        if e["kind"] == "reading":
            meters[source, e["binding"]].append(e)
        candidates = [
            i
            for i, s in enumerate(labels.events)
            if (s.source, s.binding, s.transition, s.kind)
            == (source, e["binding"], e["transition"], e["kind"])
        ]
        if not candidates:
            continue
        found = [
            i
            for i in candidates
            if labels.events[i].code == e["code"]
            and labels.events[i].direction == e["body"].get("direction", "")
            and labels.events[i].subject in (e["subject"], None)
        ]
        check(len(found) == 1, "unassigned or ambiguous predicted subject, direction or code")
        targets[found[0]].append((e["frame"]["pts_ms"], e["id"]))
    result = [series_score(s, a) for s, a in zip(labels.events, targets, strict=True)]
    classes = defaultdict(list)
    for s in labels.meters:
        classes[s.kind].append((s, meters[s.source, s.binding]))
    readings = {k: meter_scores(v) for k, v in classes.items()}
    return {
        "basis": labels.basis,
        "graph": labels.graph,
        "revision": labels.revision,
        "events": result,
        "meters": readings,
        "production_approval": False,
    }


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", type=Path)
    p.add_argument("result", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--require-pass", action="store_true")
    a = p.parse_args()
    ref = Labels.model_validate_json(a.labels.read_bytes())
    report = score(ref, json.loads(a.result.read_bytes())["events"])
    report.update(labels_sha=hash_file(a.labels), result_sha=hash_file(a.result))
    if a.out:
        check(not a.out.exists(), "report already exists")
        atomic_file(a.out, canonical(report))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if a.require_pass:
        metrics = [s["metric"] for s in report["events"] + list(report["meters"].values())]
        if ref.basis != "blind" or "FAIL" in metrics or "INSUFFICIENT" in metrics:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
