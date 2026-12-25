"""Offline A/B on identical local test media, isolated journals and no delivery to the site."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

from aistation.assets import Provider
from aistation.common import atomic_file, canonical, check, hash_file, sha
from aistation.compiler import compile_graph, source_file
from aistation.journal import ROOT, Journal, Scope
from aistation.presets import read_mapping
from aistation.rollout import substitute
from aistation.schema import Graph

from tools.score import Labels, score


def inputs(home, graph, tenant):
    check(graph.test and all(not s.loop for s in graph.sources), "finite test graphs only")
    clips = {}
    for s in graph.sources:
        row = json.loads(source_file(home, tenant, s.ref).read_bytes())
        url = urlsplit(row["uri"])
        check(row["test"] and url.scheme == "file" and not url.netloc, "offline test files only")
        clips[s.id] = hash_file(Path(unquote(url.path)))
    return clips


def replay(home, tenant, graph, labels, timeout):
    plan, digest = compile_graph(graph, home, tenant, 1)
    exe = Path(os.getenv("AIS_BUILD", ROOT / "build")) / "ais-node"
    with tempfile.TemporaryDirectory(prefix="ais-shadow-") as tmp:
        work = Path(tmp)
        for name in ("artifacts", "sources", "extensions"):
            if (home / name).exists():
                (work / name).symlink_to((home / name).resolve(), target_is_directory=True)
        atomic_file(work / "plan.json", plan)
        env = {**os.environ, "AIS_HOME": tmp, "AIS_RESULT": str(work / "result.json")}
        started = time.monotonic()
        run = subprocess.run(
            [exe, "once", work / "plan.json"], env=env, capture_output=True, timeout=timeout, check=False
        )
        check(run.returncode == 0, "isolated replay failed")
        elapsed = time.monotonic() - started
        status = json.loads((work / "result.json").read_bytes())
        metrics = status["metrics"]
        check(status["state"] == "EOS" and not metrics["outbox"]["failed"], "incomplete shadow run")
        journal = Journal(work)
        events = []
        counter = Counter()
        cursor = 0
        while True:
            batch = journal.events(Scope(tenant, True, graph.graph), after=cursor, limit=500)
            if not batch["items"]:
                break
            for e in batch["items"]:
                counter[e["binding"] + "/" + e["transition"]] += 1
            if labels:
                events.extend(batch["items"])
            cursor = batch["next"]
        analysis = metrics["analysis"]
        return {
            "sha256": digest,
            "elapsed_s": round(elapsed, 4),
            "models": {m["id"]: m["artifact"] for m in json.loads(plan)["models"]},
            "frames": analysis["frames_by_source"],
            "inference": analysis["nvinfer_images"],
            "p95_us": analysis["timing"]["mux_to_outbox"]["p95_us"],
            "events": dict(counter),
            "score": score(labels, events) if labels else None,
        }


def compare(home, tenant, original, placement, target, labels=None, timeout=300):
    clips = inputs(home, original, tenant)
    check(
        not labels or labels.graph == original.graph and labels.revision == 1,
        "label set must name the graph and revision 1",
    )
    candidate = substitute(home, tenant, original, placement, target)
    results = []
    for graph in [original, candidate]:
        results.append(replay(home, tenant, graph, labels, timeout))
        check(inputs(home, graph, tenant) == clips, "test media changed")
    a, b = results
    check(
        a["frames"] == b["frames"] and a["models"][placement] != b["models"][placement], "not comparable"
    )
    return {
        "method": "isolated sequential test replays",
        "clips": clips,
        "placement": placement,
        "truth_sha": sha(canonical(labels.model_dump())) if labels else None,
        "baseline": a,
        "candidate": b,
        "event_delta": {
            k: b["events"].get(k, 0) - a["events"].get(k, 0)
            for k in sorted(a["events"].keys() | b["events"].keys())
        },
        "production_approval": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graph", type=Path)
    p.add_argument("placement")
    p.add_argument("provider", type=Path)
    p.add_argument("--tenant", default="lab")
    p.add_argument("--home", type=Path, default=Path(os.getenv("AIS_HOME", "state")))
    p.add_argument("--labels", type=Path)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    truth = Labels.model_validate(read_mapping(args.labels)) if args.labels else None
    result = compare(
        args.home.resolve(),
        args.tenant,
        Graph.model_validate(read_mapping(args.graph)),
        args.placement,
        Provider.model_validate(read_mapping(args.provider)),
        truth,
        args.timeout,
    )
    atomic_file(args.out, canonical(result))
    print(json.dumps(result, indent=2, ensure_ascii=False))
