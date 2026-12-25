"""Reproducible V4.2 acceptance. Use the real GPU, SDK and native plugin workers, one workload at a time."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as et
from collections import Counter
from pathlib import Path

from aistation import __version__
from aistation.common import atomic_file, canonical, check, hash_file
from aistation.journal import ROOT
from aistation.models import load_engine

from tools.benchmark_upgrade import characterize
from tools.source_package import source_digest

BUILD = Path(os.environ.get("AIS_BUILD", ROOT / "build"))
BANK = Path(os.environ.get("AIS_MODEL_ROOT", os.getenv("AIS_HOME", ROOT / "state")))
CHECKS = {
    "A01": ["named_behavior_and_model_binding", "actual_hardware_canary_restore_and_missing_plugin"],
    "A02": [
        "ppe_package_second_version_no_business_change",
        "generic_export_variants_archive_and_deepstream",
    ],
    "A03": ["real_vehicle_ocr_and_subject_join", "invalid_roi_dependencies"],
    "A04": ["real_level_meter_extension"],
    "A05": ["named_behavior_and_model_binding", "dependency_guards_and_reactivation"],
    "A06": ["track_plugin_state_and_gap"],
    "A07": ["shared_points_native_scheduler", "slow_alarm_must_use_consecutive_acquisitions"],
    "A08": [
        "four_scenes_different_frequencies_and_identity",
        "four_scene_real_plan_and_evidence",
        "two_independent_cameras_and_background_correlation",
    ],
    "A09": ["ten_business_bindings_share_inference", "registered_camera_instances_batched"],
    "A10": [
        "fleet_template_pins_and_slot_replacement",
        "fleet_api_publish_query_and_restore",
        "http_release_groups",
        "actual_hardware_canary_restore_and_missing_plugin",
        "group_guard_and_rollback_after_restart",
        "real_shadow_isolated",
        "crash_after_node_acceptance_recovers_without_promotion",
    ],
    "A11": ["event_survives_reviewer_outage_five_frame_context_and_pins", "fail_open_retry"],
    "A12": [
        "plugin_registration_and_drift",
        "plugin_crash_and_timeout_do_not_block_other_rules",
        "actual_hardware_canary_restore_and_missing_plugin",
    ],
    "A13": [
        "rtsp_disconnect_smart_record_and_hot_change",
        "real_sensor_mix",
        "unknown_cannot_open_or_recover",
        "live_reading_is_not_reused_after_offline_stop_or_new_revision",
    ],
    "A14": [
        "four_scene_real_plan_and_evidence",
        "event_survives_reviewer_outage_five_frame_context_and_pins",
    ],
    "A15": ["api_asset_lifecycle_and_schema_discovery"],
}


def save(file, data):
    atomic_file(
        file, (json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode(), 0o644
    )


def suite(xml):
    tests = []
    categories = Counter()
    summary = et.parse(xml).getroot().find("testsuite")
    for case in summary.iter("testcase"):
        props = {
            p.get("name"): json.loads(p.get("value"))
            for p in case.iter("property")
            if p.get("name") in ("categories", "proof")
        }
        flags = props.pop("categories", [])
        categories.update(flags)
        status = next((k for k in ("error", "failure", "skipped") if case.find(k) is not None), "passed")
        tests.append(
            dict(
                name=case.get("name"),
                module=case.get("classname"),
                seconds=float(case.get("time")),
                categories=flags,
                status=status,
                **props,
            )
        )
    check(len(tests) == int(summary.get("tests")) and tests, "incomplete test report")
    return {
        "seconds": float(summary.get("time")),
        "total": len(tests),
        "results": dict(Counter(t["status"] for t in tests)),
        "categories_overlap": dict(categories),
        "tests": tests,
    }


def index(summary):
    lookup = {}
    for test in summary["tests"]:
        key = test["name"].split("[")[0].removeprefix("test_")
        lookup.setdefault(key, []).append(test)
    records = {}
    for criterion, required in CHECKS.items():
        hits = [v for k in required for v in lookup.get(k, ())]
        ok = all(k in lookup for k in required) and all(t["status"] == "passed" for t in hits)
        records[criterion] = {
            "scope": "BACKEND_ONLY" if criterion == "A15" else "ENGINEERING",
            "passed": ok,
            "tests": [v["name"] for v in hits],
        }
    return records


def binary_hashes():
    return {
        f: hash_file(BUILD / f)
        for f in (
            "ais-node",
            "libais_parsers.so",
            "ais-extension",
            "ais-replay",
            "plugins/hands.so",
            "plugins/level.so",
        )
    }


def cli(*args, **kwargs):
    subprocess.run([sys.executable, "-m", *args], check=True, **kwargs)


def validate_pairs(data, digests):
    check(
        data["identical_plan"]
        and data["streams"] == 8
        and data["model"] == "yolox-s"
        and data["period_ms"] == 200
        and data["tracker"] == "nvdcf",
        "different replay workload",
    )
    check(
        data["binaries"]["v4"]["ais-node"] != digests["ais-node"]
        and all(
            data["binaries"]["candidate"][k] == digests[k] for k in ("ais-node", "libais_parsers.so")
        ),
        "stale benchmark",
    )
    rows = data["runs"]
    paired = Counter((r["pair"], r["side"]) for r in rows)
    count = len(rows) // 2
    check(
        count >= 5
        and paired == Counter((i, s) for i in range(1, count + 1) for s in ("v4", "candidate")),
        "incomplete replay pairs",
    )
    check(
        all(
            r["decoded"] == data["decoded"] > 0
            and r["sampled"] == data["sampled"] > 0
            and r["copies"] == data["streams"]
            and not r["overload_drops"]
            and not r["jpeg_errors"]
            and r["sampled_gpu_mib"] > 0
            and r["sampled_rss_mib"] > 0
            and r["sampled_cpu_s"] > 0
            for r in rows
        ),
        "invalid replay counters",
    )
    stats = {key: characterize([r for r in rows if r["side"] == key]) for key in ("v4", "candidate")}
    change = {k: round(100 * (stats["candidate"][k] / v - 1), 3) for k, v in stats["v4"].items() if v}
    check(
        stats == data["median"] and change == data["candidate_delta_percent"],
        "inconsistent replay summary",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "output" / "acceptance")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument(
        "--baseline", type=Path, help="Directory with pre-upgrade ais-node and libais_parsers.so"
    )
    choice.add_argument(
        "--benchmark", type=Path, help="Existing paired report, verified against these binaries"
    )
    p.add_argument("--live-seconds", type=int, default=0, choices=(0, 30, 60, 120))
    p.add_argument("--artifact", help="Select one YOLOX-S artifact for load tests")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    probe = json.loads(subprocess.check_output([BUILD / "ais-node", "probe"], timeout=30))
    digests = binary_hashes()
    source = source_digest()
    cli("tools.schemas", "--check")
    cli("ruff", "check", "control", "tests", "tools")
    cli("ruff", "format", "--check", "control", "tests", "tools")
    subprocess.run(["ctest", "--test-dir", BUILD, "--output-on-failure"], check=True)
    xml = out / "run.xml"
    cli("pytest", "-q", "--tb=short", "--junitxml", xml)
    report = suite(xml)
    checks = index(report)
    check(
        report["results"] == {"passed": report["total"]} and all(v["passed"] for v in checks.values()),
        "incomplete acceptance suite",
    )
    report.update(
        version=__version__,
        probe=probe,
        binaries=digests,
        source_sha=source,
        checks=checks,
        production_approval=False,
        boundaries=[
            "A02 repackages existing weights",
            "A03 uses synthetic locator and OCR fixtures",
            "A04 calibrated synthetic level",
            "A06 scripted landmarks",
            "A08 composed fixture",
            "A11 simulated VLM service",
            "A15 no UI",
        ],
    )
    area = next(
        v["proof"] for v in report["tests"] if v["name"] == "test_four_scene_real_plan_and_evidence"
    )
    save(out / "v42-area.json", area)
    if args.baseline or args.live_seconds:
        if not args.artifact:
            choices = [
                p.parent.name
                for p in (BANK / "artifacts").glob("*/manifest.json")
                if load_engine(BANK, p.parent.name, False).id == "yolox-s"
            ]
            check(len(choices) == 1, "use --artifact for this bank")
            args.artifact = choices[0]
        check(load_engine(BANK, args.artifact).id == "yolox-s", "expected YOLOX-S")
    if args.baseline:
        args.benchmark = out / "v42-benchmark.json"
        video = Path(os.environ["DS_ROOT"]) / "samples" / "streams" / "sample_720p.mp4"
        cli(
            "tools.benchmark_upgrade",
            video,
            args.artifact,
            "--baseline",
            args.baseline,
            "--out",
            args.benchmark,
        )
    if args.benchmark:
        data = json.loads(args.benchmark.read_bytes())
        validate_pairs(data, digests)
        check(
            hash_file(Path(os.environ["DS_ROOT"]) / "samples/streams/sample_720p.mp4")
            == data["source_sha"]
            and data["source"] == "sample_720p.mp4"
            and load_engine(BANK, data["artifact"]).id == data["model"]
            and (not args.artifact or args.artifact == data["artifact"]),
            "benchmark media or model drift",
        )
        check(
            data["gpu"]
            == subprocess.check_output(
                [
                    "nvidia-smi",
                    "--id=0",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                text=True,
            ).strip(),
            "wrong GPU",
        )
        save(out / "v42-benchmark.json", data)
        checks["A16"] = {
            "scope": "PAIRED_REPLAY",
            "passed": True,
            "median": data["median"],
            "delta_percent": data["candidate_delta_percent"],
        }
    else:
        checks["A16"] = {"scope": "NO_BASELINE", "passed": None}
    if args.live_seconds:
        path = out / "v42-rtsp-8x1080.jsonl"
        with path.open("wb") as stream:
            cli(
                "tools.live_probe",
                args.artifact,
                "--streams",
                "8",
                "--seconds",
                str(args.live_seconds),
                "--interval",
                "10",
                "--clip-interval",
                "30",
                "--live-slots",
                "8",
                "--timeout-us",
                "40000",
                "--queue",
                "8",
                "--sdk-1080p",
                stdout=stream,
                env={**os.environ, "MALLOC_ARENA_MAX": "3", "MALLOC_TRIM_THRESHOLD_": "131072"},
            )
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        end = rows[-1]
        check(
            end["analysed"] == end["selected"] == end["scheduled_images"]
            and end["analysed"] > 0
            and len(end["frames_after_drain"]) == 8
            and end["selected_by_source"] == end["frames_after_drain"]
            and all(v > 0 for v in end["frames_after_drain"].values())
            and not any(
                end[k]
                for k in (
                    "overload",
                    "broken_requests",
                    "clip_errors",
                    "image_failures",
                    "pending_writes",
                    "missing",
                )
            )
            and end["clips"] == end["playable"] == end["clip_requests"] > 0
            and end["integrity"] == "ok"
            and rows[-2]["nvdec_sources"] == 8,
            "live validation failed",
        )
        report["live"] = {k: v for k, v in end.items() if k != "timing"} | {
            "seconds": args.live_seconds,
            "p95_upper_us": end["timing"]["decoded_to_outbox"]["lifetime_p95_upper_us"],
        }
    check(binary_hashes() == digests, "binaries changed during test")
    check(source_digest() == source, "source changed during test")
    save(out / "v42-regression.json", report)
    print(
        canonical(
            {
                "tests": report["total"],
                "recorded": list(checks),
                "version": __version__,
                "production_approval": False,
            }
        ).decode()
    )


if __name__ == "__main__":
    main()
