"""A10. Staged model replacement for three loopback sources via a real HTTP server and native node."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import httpx
import pytest
from aistation import __version__
from aistation.auth import Principal, issue
from aistation.compiler import register_source
from aistation.presets import read_mapping
from aistation.run import ROOT, launch

from tools.live_probe import start, wait_for


@pytest.mark.gpu
@pytest.mark.live
def test_http_release_groups(proof):
    evidence = {
        "version": __version__,
        "transport": "HTTP loopback",
        "rtsp": 3,
        "synthetic": True,
        "production_approval": False,
    }
    with (
        tempfile.TemporaryDirectory(prefix="ais-release-http-", dir="/tmp") as tmp,
        contextlib.ExitStack() as stack,
    ):
        h = Path(tmp)
        for ref in ("cam1", "cam2", "cam3"):
            log = h / (ref + ".log")
            stack.enter_context(
                start(
                    [os.getenv("AIS_GI_PYTHON", "/usr/bin/python3"), ROOT / "tools/rtsp_fixture.py"],
                    log,
                    h,
                )
            )
            uri = wait_for(
                lambda log=log: next(
                    (line for line in log.read_text().splitlines() if line.startswith("rtsp://")), None
                ),
                10,
            )
            register_source(h, "lab", ref, uri, True)
        ids = {}
        bank = Path(os.getenv("AIS_MODEL_ROOT", os.getenv("AIS_HOME", ROOT / "state")))
        for root in [bank, Path(os.getenv("AIS_VALIDATION_ROOT", ROOT / ".local/validation"))]:
            for f in (root / "artifacts").glob("*/manifest.json"):
                row = json.loads(f.read_bytes())
                model = row["id"]
                if row["version"] != "1.0.0":
                    continue
                if model not in ("yolox-s", "dfine-n") or model in ids:
                    continue
                ids[model] = f.parent.name
                shutil.copytree(f.parent, h / "artifacts" / ids[model])
        assert set(ids) == {"dfine-n", "yolox-s"}
        secret = issue(h, "qa", Principal(tenant="lab", test=True, role="admin")).read_text().strip()
        log = stack.enter_context((h / "serve.log").open("w"))
        url, _ = stack.enter_context(launch(h, 0, output=log))
        client = stack.enter_context(
            httpx.Client(
                base_url=url, headers={"Authorization": "Bearer " + secret}, trust_env=False, timeout=60
            )
        )

        def get(path):
            return client.get("/v4/" + path).raise_for_status().json()

        def post(path, data):
            result = client.post("/v4/" + path, json=data)
            assert result.is_success, (path, result.status_code, result.text[:500])
            return result.json()

        assert client.get("/healthz").json()["version"] == __version__

        def asset(data):
            r = post("catalog", data)
            for target in ["VALIDATED", "RELEASED"]:
                r = post(
                    "catalog/{kind}/{id}/{version}/transition".format(**r),
                    {
                        "target": target,
                        "expected": r["status"],
                        "digest": r["digest"],
                        "reason": "test namespace verification",
                    },
                )
            return r

        for model, digest in ids.items():
            asset(
                {
                    "kind": "model",
                    "id": model,
                    "version": "1.0.0",
                    "title": model,
                    "variants": {"default": digest},
                    "capabilities": {"object.person.detect": "1"},
                }
            )

        def sample(name):
            return read_mapping(ROOT / "profiles/catalog" / (name + ".yaml"))

        asset(sample("dwell"))
        asset(sample("gate"))
        assert len(get("discovery")["items"]) == 4
        yard = sample("yard")
        south = sample("instance")
        south["graph"] = "south"
        south["values"]["camera"] = "cam3"

        def apply(spec, rev):
            g = post("instances", spec)
            payload = {"expected": rev, "graph": g, "require_in_place": bool(rev)}
            preview = post("validate", payload)
            accepted = post("graphs", payload)
            assert preview["digest"] == accepted["digest"]
            return preview["impact"]

        def node(graph):
            return get("graphs/" + graph)["node"]

        def healthy(graph, revision):
            row = node(graph)
            if row["state"] != "RUNNING" or row["revision"] != revision:
                return False
            m = row["metrics"]
            expected = {"east", "west"} if graph == "yard" else {"view"}
            ok = set(m["sources"]) == expected and all(
                v["nvdec"] and m["analysis"]["frames_by_source"].get(k, 0) >= 6
                for k, v in m["sources"].items()
            )
            return m if ok else False

        apply(yard, 0)
        apply(south, 0)
        m = wait_for(lambda: healthy("yard", 1), 25)
        old_id = m["pipeline_id"]
        wait_for(lambda: healthy("south", 1), 25)
        yard["cameras"]["east"]["values"]["duration"] = 900
        impact = apply(yard, 1)
        assert impact["action"] == "POLICY" and impact["initialized_bindings"] == ["east.loiter"]
        preserved = wait_for(lambda: healthy("yard", 2), 25)
        assert preserved["pipeline_id"] == old_id
        assert impact["preserved_bindings"] == ["west.loiter"]
        before = {k: v["decoded"] for k, v in preserved["sources"].items()}
        evidence["changed_only"] = impact["initialized_bindings"]
        evidence["preserved"] = impact["preserved_bindings"]
        request = sample("rollout")
        request.update(
            groups=[[{"graph": "south", "expected": 1}], [{"graph": "yard", "expected": 2}]],
            observe_ms=400,
            max_p95_ms=2500,
            max_drops=3,
            min_frames_per_source=5,
        )
        status = post("rollouts", request)
        assert status["state"] == "READY"
        path = "rollouts/" + request["id"]

        def move(info, action="advance"):
            return post(
                path + "/steps",
                {"action": action, "expected": info["version"], "reason": "private release test"},
            )

        status = move(status)
        assert status["state"] == "OBSERVING"
        wait_for(lambda: healthy("south", 2), 25)
        original = node("yard")
        assert original["revision"] == 2 and original["metrics"]["pipeline_id"] == old_id
        assert all(original["metrics"]["sources"][k]["decoded"] > v for k, v in before.items())
        assert get("graphs/yard/versions/2")["models"][0]["provider"]["id"] == "yolox-s"
        assert get("graphs/south/versions/2")["models"][0]["provider"]["id"] == "dfine-n"
        evidence["first_group"] = {"south": "dfine-n", "yard": "yolox-s", "yard_continuous": True}
        status = move(status)
        assert status["state"] == "OBSERVING"
        m = wait_for(lambda: healthy("yard", 3), 25)
        assert len(m["sources"]) == 2 and m["pipeline_id"] != old_id
        assert all(
            k["providers"]["main"]["id"] == "dfine-n"
            for k in get("graphs/yard/versions/3")["instance"]["cameras"].values()
        )
        evidence["second_group"] = {
            "yard": "dfine-n",
            "members": 2,
            "batched": m["analysis"]["batch_histogram"],
        }
        status = move(status)
        assert status["state"] == "COMPLETE"
        status = move(status, "rollback")
        assert status["state"] == "ROLLED_BACK"
        for name, rev in [("yard", 4), ("south", 3)]:
            m = wait_for(lambda name=name, rev=rev: healthy(name, rev), 25)
            assert get(f"graphs/{name}/versions/{rev}")["models"][0]["provider"]["id"] == "yolox-s"
            assert get(f"graphs/{name}/versions/{rev}") == get(f"graphs/{name}/versions/{rev - 2}")
            evidence[name + "_restored"] = {
                "revision": rev,
                "family": "yolox-s",
                "frames": m["analysis"]["frames_by_source"],
            }
            assert post("graphs/" + name + "/stop", {"expected": rev})["state"] == "STOPPED"
        evidence["history"] = [row["state"] for row in get(path)["history"]]
        evidence["status"] = status["state"]
    proof(**evidence)
