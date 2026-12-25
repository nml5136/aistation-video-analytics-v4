"""Code shared by the offline packager and the control service. No GPU libraries."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


class Strict(BaseModel):
    model_config = ConfigDict(
        validate_default=True, extra="forbid", allow_inf_nan=False, str_strip_whitespace=False
    )


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def identifier(value: str) -> str:
    check(bool(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,62}", value)), "invalid identifier")
    return value


def confined(root: Path, relative: str, *, exists: bool = True) -> Path:
    root = root.resolve()
    path = (root / relative).resolve(strict=exists)
    check(path.is_relative_to(root) and path != root, "outside configured root")
    return path


def atomic_file(path: Path, data: bytes, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            os.fchmod(out.fileno(), mode)
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(tmp).unlink(missing_ok=True)


def random_id() -> str:
    return os.urandom(16).hex()
