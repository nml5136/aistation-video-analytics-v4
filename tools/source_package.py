"""Reproducible source-only bundle with an integrity manifest. No engines, media or runtime state."""

from __future__ import annotations

import gzip
import io
import json
import tarfile
from pathlib import Path

from aistation import __version__
from aistation.common import atomic_file, check, hash_file, sha

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "aistation-video-analytics-v4"
# Only release these paths. User state and generated build trees must never enter the archive.
SOURCES = [
    ".clang-format",
    ".dockerignore",
    ".gitignore",
    "CMakeLists.txt",
    "Makefile",
    "pyproject.toml",
    "station",
    "uv.lock",
    "contracts/*.sql",
    "contracts/*.proto",
    "contracts/*.in",
    "contracts/generated/*.json",
    "control/aistation/*.py",
    "native/include/ais/*.hpp",
    "native/kernels/*.cu",
    "native/src/*.cpp",
    "native/tests/*.cpp",
    "deploy/Containerfile",
    "deploy/compose.yaml",
    "sdk/*.h",
    "plugins/CMakeLists.txt",
    "plugins/*/manifest.yaml",
    "plugins/*/plugin.cpp",
    "profiles/business/*.yaml",
    "profiles/catalog/*.yaml",
    "profiles/graphs/*.yaml",
    "profiles/graphs/*.json",
    "profiles/models/*.json",
    "tests/*.py",
    "tests/fixtures/panel-truth.json",
    "tools/*.py",
    "tools/panel_report.html",
]
DOCUMENTS = [
    "README.md",
    "sdk/README.md",
    "docs/*.md",
    "reports/仪表回放.html",
    "reports/verification/*.json",
    "reports/verification/*.jsonl",
]


def files(patterns):
    paths = set()
    for pattern in patterns:
        found = list(ROOT.glob(pattern))
        check(found, "missing release path " + pattern)
        for path in found:
            check(path.is_file() and path.resolve() == path, "expected a local file")
            key = path.relative_to(ROOT).as_posix()
            check(
                "\n" not in key and "\\" not in key and not path.name.startswith(".env"), "invalid file"
            )
            paths.add(key)
    return sorted(paths)


def manifest(names):
    return "".join(f"{hash_file(ROOT / key)}  {key}\n" for key in names).encode()


def source_digest():
    return sha(manifest(files(SOURCES)))


def main():
    src = source_digest()
    report = json.loads((ROOT / "reports/verification/v42-regression.json").read_bytes())
    check(
        report["source_sha"] == src and report["version"] == __version__,
        "re-run verification for this source",
    )
    names = files(SOURCES + DOCUMENTS)
    sums = manifest(names)
    target = ROOT / "output" / f"aistation-video-analytics-v{__version__}-source.tar.gz"
    buf = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as bundle,
    ):
        for name in [*names, "SHA256SUMS.txt"]:
            info = tarfile.TarInfo(PREFIX + "/" + name)
            data = sums if name == "SHA256SUMS.txt" else (ROOT / name).read_bytes()
            info.mode = 0o755 if name == "station" else 0o644
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    check(source_digest() == src and manifest(names) == sums, "release files changed")
    atomic_file(target, buf.getvalue(), 0o644)
    digest = hash_file(target)
    atomic_file(target.with_name(target.name + ".sha256"), f"{digest}  {target.name}\n".encode(), 0o644)
    print(json.dumps({"file": target.name, "included": len(names), "sha256": digest, "source_sha": src}))


if __name__ == "__main__":
    main()
