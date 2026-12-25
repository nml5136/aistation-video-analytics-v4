from __future__ import annotations

import itertools
import random

import pytest
from conftest import ROOT

from tools.score import Labels, pair, score


def test_general_time_assignment_matches_exhaustive():
    rng = random.Random(911)
    for _ in range(75):
        a = [(rng.randrange(10), str(i)) for i in range(rng.randrange(5))]
        b = [(rng.randrange(10), str(i)) for i in range(rng.randrange(5))]
        tolerance = rng.randrange(5)
        best = (0, 0)
        for n in range(min(len(a), len(b)) + 1):
            for left in itertools.combinations(a, n):
                for right in itertools.permutations(b, n):
                    costs = [abs(l[0] - r[0]) for l, r in zip(left, right, strict=True)]
                    if all(d <= tolerance for d in costs):
                        best = max(best, (n, -sum(costs)))
        result = pair(a, b, tolerance)
        assert (len(result), -sum(abs(x["delta_ms"]) for x in result)) == best
        assert len({r["event"] for r in result}) == len(result)
        assert result == pair(a[::-1], b[::-1], tolerance)


def event(i, t):
    return {
        "id": str(i),
        "graph": "test",
        "test": True,
        "revision": 3,
        "frame": {"source": "A", "session": "first", "pts_ms": t},
        "code": "V01",
        "binding": "process",
        "subject": "t1",
        "kind": "alarm",
        "transition": "OPEN",
        "body": {},
    }


def test_duplicate_events_are_not_retries():
    ref = Labels(
        graph="test",
        revision=3,
        basis="blind",
        events=[
            {
                "source": "A",
                "code": "V01",
                "binding": "process",
                "tolerance_ms": 1000,
                "negative_clips": ["neg" + str(i) for i in range(20)],
                "truth": [{"id": "t" + str(i), "pts_ms": i * 10000} for i in range(20)],
            }
        ],
    )
    outputs = [event(i, i * 10000) for i in range(18)]
    outputs += [
        event(18, 5000),
        event(19, 15000),
        event(18, 5000),
        event(20, 0) | {"transition": "RECOVER"},
    ]
    r = score(ref, outputs)["events"][0]
    assert r["metric"] == "PASS" and r["recall"] == r["precision"] == 0.9
    outputs.append(event(21, 1))
    r = score(ref, outputs)["events"][0]
    assert r["metric"] == "FAIL" and r["precision"] == 18 / 21
    assert score(ref, [])["events"][0]["metric"] == "INSUFFICIENT"
    with pytest.raises(ValueError, match="collision"):
        score(ref, outputs + [event(1, 0)])
    with pytest.raises(ValueError, match="scope"):
        score(ref, [event(2, 0) | {"test": False}])


def test_unreadable_values_and_wrong_field_are_hard_failures():
    ref = Labels.model_validate_json((ROOT / "tests/fixtures/panel-truth.json").read_bytes())
    records = []
    for s in ref.meters:
        for row in s.truth:
            good = row.value is not None
            body = {
                "point": s.point,
                "calibration": s.version,
                "unit": s.unit,
                "type": s.kind,
                "valid": good,
                "quality": "GOOD" if good else "INVALID",
            }
            if good:
                body.update(value=row.value, raw=row.raw)
            records.append(
                {
                    "id": row.id,
                    "graph": "panel",
                    "revision": 1,
                    "test": True,
                    "frame": {"source": "process", "session": "one", "pts_ms": row.pts_ms},
                    "code": "I01",
                    "binding": s.binding,
                    "subject": s.point,
                    "kind": "reading",
                    "transition": "GOOD" if good else "INVALID",
                    "body": body,
                }
            )
    clean = score(ref, records)
    assert all(g["metric"] == "INSUFFICIENT" and g["coverage"] == 1 for g in clean["meters"].values())
    assert not clean["production_approval"]
    records[3]["body"]["value"] = 0.4
    records[-1]["body"]["raw"] = "-3.2"
    r = score(ref, records)["meters"]
    assert all(g["metric"] == "FAIL" for g in r.values())
    assert r["digital"]["exact_field"] == 0.75
    assert r["analog"]["faults"][0]["sample"] == "a3"
    assert score(ref, records[1:])["meters"]["analog"]["missing"] == 1
