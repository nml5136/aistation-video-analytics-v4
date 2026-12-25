"""Private gRPC transport. Contains no decoder, model loader or frame path."""

from __future__ import annotations

import json
from pathlib import Path

import grpc
import station_pb2 as pb
import station_pb2_grpc as rpc

from .common import now_ms
from .journal import Scope


def key(scope: Scope):
    return pb.GraphKey(tenant=scope.tenant, graph=scope.graph, test=scope.test)


def state(r):
    return {
        "graph": r.key.graph,
        "test": r.key.test,
        "revision": r.revision,
        "digest": r.sha256,
        "state": r.state,
        "detail": r.detail,
        "lease_until_ms": r.lease_until_ms,
        "metrics": json.loads(r.metrics or b"{}"),
    }


class Node:
    def __init__(self, home: Path, ttl_ms: int = 90000):
        self.ttl = ttl_ms
        path = (home / "run/node.sock").resolve()
        self.channel = grpc.insecure_channel(f"unix:{path}", options=[("grpc.enable_retries", 0)])
        self.rpc = rpc.NodeStub(self.channel)

    def capabilities(self):
        r = self.rpc.Capabilities(pb.Empty(), timeout=3)
        return {
            "version": r.version,
            "instance": r.instance,
            "sdk": r.sdk,
            "plugins": list(r.plugins),
            "gpu": list(r.gpu),
            "operators": list(r.operators),
        }

    def inspect(self, scope: Scope):
        try:
            return state(self.rpc.Inspect(key(scope), timeout=5))
        except grpc.RpcError as e:
            if e.code() == grpc.StatusCode.NOT_FOUND:
                return None
            raise

    def proposal(
        self, scope: Scope, revision: int, expected: int, data: bytes, digest: str, in_place: bool
    ):
        return pb.Deployment(
            key=key(scope),
            revision=revision,
            expected=expected,
            plan=data,
            sha256=digest,
            lease_until_ms=now_ms() + self.ttl,
            require_in_place=in_place,
        )

    def preview(
        self,
        scope: Scope,
        revision: int,
        expected: int,
        data: bytes,
        digest: str,
        in_place: bool = False,
    ):
        change = self.rpc.Preview(
            self.proposal(scope, revision, expected, data, digest, in_place), timeout=30
        )
        return {
            "action": change.action,
            "in_place": change.in_place,
            "retained_sources": list(change.retained_sources),
            "starting_sources": list(change.starting_sources),
            "stopping_sources": list(change.stopping_sources),
            "preserved_bindings": list(change.preserved_bindings),
            "initialized_bindings": list(change.initialized_bindings),
        }

    def deploy(
        self,
        scope: Scope,
        revision: int,
        expected: int,
        data: bytes,
        digest: str,
        in_place: bool = False,
    ):
        request = self.proposal(scope, revision, expected, data, digest, in_place)
        return state(self.rpc.Reconcile(request, timeout=45))

    def renew(self, scope: Scope, revision: int):
        return state(
            self.rpc.Renew(
                pb.Lease(key=key(scope), revision=revision, until_ms=now_ms() + self.ttl), timeout=10
            )
        )

    def stop(self, scope: Scope, revision: int):
        return state(self.rpc.Stop(pb.StopRequest(key=key(scope), revision=revision), timeout=25))

    def close(self):
        self.channel.close()
