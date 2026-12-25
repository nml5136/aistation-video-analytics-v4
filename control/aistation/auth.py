"""Rootless, single-node API credentials. Separate identities for live and lab."""

from __future__ import annotations

import json
import secrets
from pathlib import Path
from typing import Literal

from .common import Name, Strict, atomic_file, canonical, check, identifier, sha


class Principal(Strict):
    tenant: Name
    test: bool
    role: Literal["admin", "read", "consumer"]


def issue(home: Path, name: str, principal: Principal, rotate: bool = False):
    directory = home / "access"
    keyfile = directory / (identifier(name) + ".token")
    index = directory / (name + ".json")
    check(rotate or (not keyfile.exists() and not index.exists()), "credential already exists")
    token = secrets.token_urlsafe(40)
    atomic_file(keyfile, (token + "\n").encode())
    atomic_file(index, canonical({"sha256": sha(token.encode()), "principal": principal.model_dump()}))
    return keyfile


def authorize(home: Path, token: str) -> Principal | None:
    if not 24 <= len(token) <= 200:
        return None
    digest = sha(token.encode())
    for path in (home / "access").glob("*.json"):
        row = json.loads(path.read_bytes())
        if secrets.compare_digest(digest, row["sha256"]):
            return Principal.model_validate(row["principal"])
    return None
