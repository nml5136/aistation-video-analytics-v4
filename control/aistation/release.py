"""Local receipt import. The reviewer and report authority live outside the inference process."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import TypeAdapter

from .common import Digest, Name, Strict, atomic_file, canonical, check, confined, hash_file, identifier


class Approval(Strict):
    tenant: Name
    kind: Literal["models", "points", "assets"]
    digest: Digest
    report_sha: Digest
    reviewer: str
    decision: Literal["approved"]


def validate(data: bytes, tenant: str, kind: str, digest: str):
    item = Approval.model_validate_json(data)
    check((item.tenant, item.kind, item.digest) == (tenant, kind, digest), "approval identity mismatch")
    check(
        1 <= len(item.reviewer.strip()) <= 128 and item.reviewer.isprintable(),
        "missing operator identity",
    )
    return item


def receipt(home: Path, tenant: str, kind: str, digest: str):
    root = home / "approvals" / identifier(tenant)
    path = confined(root, identifier(kind) + "/" + TypeAdapter(Digest).validate_python(digest) + ".json")
    item = validate(path.read_bytes(), tenant, kind, digest)
    proof = confined(root, "reports/" + item.report_sha)
    check(
        proof.is_file() and proof.stat().st_size > 0 and hash_file(proof) == item.report_sha,
        "approval evidence changed",
    )
    return item


def import_receipt(home: Path, tenant: str, data: bytes, report: Path):
    item = Approval.model_validate_json(data)
    validate(data, tenant, item.kind, item.digest)
    check(report.is_file() and 0 < report.stat().st_size <= 64 * 1024 * 1024, "invalid report size")
    check(hash_file(report) == item.report_sha, "approval evidence hash mismatch")
    root = home / "approvals" / identifier(tenant)
    path = root / item.kind / (item.digest + ".json")
    check(not path.exists(), "an approval already exists for this digest")
    saved = root / "reports" / item.report_sha
    if not saved.exists():
        atomic_file(saved, report.read_bytes())
    check(hash_file(saved) == item.report_sha, "archived approval evidence changed")
    atomic_file(path, canonical(item.model_dump()))
    return receipt(home, tenant, item.kind, item.digest)
