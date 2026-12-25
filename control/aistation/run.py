"""Foreground launcher. Only children started here are signalled on exit."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import select
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from .common import check, identifier

ROOT = Path(__file__).resolve().parents[2]


def terminate(child: subprocess.Popen):
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=45)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
        raise RuntimeError("child failed to drain")


@contextlib.contextmanager
def launch(
    home: Path, port: int, *, output=None, stopped=lambda: False, restart_fd=None, admins=(), relays=()
):
    import httpx

    home = home.resolve()
    check(len(os.fsencode(home / "run/node.sock")) < 104, "AIS_HOME too long for a Unix socket")
    check(0 <= port <= 65535, "invalid port")
    node = Path(os.environ.get("AIS_BUILD", ROOT / "build")) / "ais-node"
    check(node.is_file(), "build ais-node first with ./station build")
    env = {**os.environ, "AIS_HOME": str(home)}
    env.pop("AIS_STATION_RESTART_FD", None)
    env["AIS_STATION_ADMINS"] = json.dumps(list(admins))
    env["AIS_STATION_RELAYS"] = json.dumps(list(relays))
    (home / "run").mkdir(mode=0o700, parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        lock = stack.enter_context((home / "run/launcher.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        listener = stack.enter_context(socket.socket())
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        children = []

        def start(args, **kwargs):
            p = subprocess.Popen(
                args, env=env, start_new_session=True, stdout=output, stderr=output, **kwargs
            )
            stack.callback(terminate, p)
            children.append(p)

        def check_alive():
            for child in children:
                if child.poll() is not None:
                    raise RuntimeError(f"process exited during startup ({child.returncode})")
            if stopped():
                raise InterruptedError

        start([node, "serve"])
        deadline = time.monotonic() + 35
        while not (home / "run/node.sock").is_socket():
            check_alive()
            check(time.monotonic() < deadline, "native node startup timeout")
            time.sleep(0.05)
        check_alive()
        api_fds = [listener.fileno()]
        if restart_fd is not None:
            env["AIS_STATION_RESTART_FD"] = str(restart_fd)
            api_fds.append(restart_fd)
        start(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "aistation.api:create_app",
                "--factory",
                "--fd",
                str(listener.fileno()),
                "--no-access-log",
                "--no-proxy-headers",
            ],
            pass_fds=tuple(api_fds),
        )
        with httpx.Client(timeout=1, trust_env=False) as client:
            while True:
                check_alive()
                check(time.monotonic() < deadline, "control API startup timeout")
                try:
                    if client.get(url + "/readyz").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)
        listener.close()
        yield url, children


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.environ.get("AIS_PORT", "18942")))
    parser.add_argument(
        "--jetlinks-admin", action="append", default=[], type=identifier, metavar="CREDENTIAL"
    )
    parser.add_argument("--jetlinks-relay", action="append", default=[], metavar="RTSP_ORIGIN")
    parser.add_argument(
        "--allow-restart",
        action="store_true",
        help="Permit the named station operators to restart an idle instance",
    )
    args = parser.parse_args()
    if (args.allow_restart or args.jetlinks_relay) and not args.jetlinks_admin:
        parser.error("station management needs --jetlinks-admin CREDENTIAL")
    if args.jetlinks_relay:
        from .station_api import relay_origin

        try:
            args.jetlinks_relay = list(dict.fromkeys(relay_origin(url) for url in args.jetlinks_relay))
        except ValueError:
            parser.error("expected an approved RTSP relay origin without credentials or path")
    stop = False

    def signal_stop(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal_stop)
    try:
        while not stop:
            with contextlib.ExitStack() as stack:
                reader = writer = None
                if args.allow_restart:
                    reader, writer = os.pipe()
                    stack.callback(os.close, reader)
                    stack.callback(os.close, writer)
                with launch(
                    Path(os.environ.get("AIS_HOME", "state")),
                    args.port,
                    stopped=lambda: stop,
                    restart_fd=writer,
                    admins=args.jetlinks_admin,
                    relays=args.jetlinks_relay,
                ) as (url, children):
                    print("AIStation V4 ready", url, flush=True)
                    while not stop:
                        if any(p.poll() is not None for p in children):
                            raise RuntimeError("native node or control API exited")
                        if reader is None:
                            time.sleep(0.2)
                        elif select.select([reader], [], [], 0.2)[0] and os.read(reader, 1) == b"R":
                            print("AIStation V4 restarting idle station", flush=True)
                            break
    except InterruptedError:
        return
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"startup failed: {exc}") from None


if __name__ == "__main__":
    main()
