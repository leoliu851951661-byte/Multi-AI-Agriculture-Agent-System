"""serving.py — bring the MCP servers up for a block of code, then tear down.

A thin, reusable wrapper around serve_mcp.py used by both the test suite (the
`mcp_urls` session fixture) and the one-command check scripts. It spawns one
child process per server (only for ports not already listening), waits until the
ports actually accept connections, yields the label->URL map, and on exit stops
only the processes it started (so a server you launched by hand keeps running).

  local_farm_sensors -> http://127.0.0.1:9101/mcp
  external_services  -> http://127.0.0.1:9102/mcp
"""
from __future__ import annotations

import contextlib
import pathlib
import socket
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
PY = sys.executable
HOST = "127.0.0.1"
PORTS = {"local": 9101, "external": 9102}
URLS = {label: f"http://{HOST}:{port}/mcp" for label, port in PORTS.items()}


def port_open(port: int, timeout: float = 0.5) -> bool:
    """Return True if 127.0.0.1:port is accepting TCP connections.

    Args:
        port: The TCP port to probe.
        timeout: Seconds to wait for the connection before giving up.

    Returns:
        True if the port accepts a connection, False otherwise.
    """
    try:
        with socket.create_connection((HOST, port), timeout):
            return True
    except OSError:
        return False


def _wait_for_ports(ports, timeout: float = 25.0) -> bool:
    """Block until every port is open, or the timeout expires.

    Args:
        ports: Iterable of TCP ports that must all become reachable.
        timeout: Total seconds to wait across all ports.

    Returns:
        True if all ports came up in time, else False.
    """
    deadline = time.time() + timeout
    for port in ports:
        while not port_open(port):
            if time.time() > deadline:
                return False
            time.sleep(0.3)
    return True


@contextlib.contextmanager
def serve_mcp_background(log_path: str | None = None):
    """Ensure both MCP servers run for the duration of the block.

    Spawns a `serve_mcp.py <which>` child for each port that is not already
    listening (an already-running server is reused, not duplicated), waits for
    every port to accept connections, yields the label->URL map, and on exit
    terminates only the children this call started.

    Args:
        log_path: Optional file to capture spawned servers' stdout/stderr. When
            None, child output is discarded.

    Yields:
        The mapping of server label to MCP endpoint URL (see module URLS).

    Raises:
        RuntimeError: If a spawned server does not start listening in time.
    """
    log = open(log_path, "w") if log_path else subprocess.DEVNULL
    started: list[subprocess.Popen] = []
    try:
        for which, port in PORTS.items():
            if port_open(port):
                continue  # reuse a server that is already up
            proc = subprocess.Popen(
                [PY, str(ROOT / "serve_mcp.py"), which],
                stdout=log, stderr=log,
            )
            started.append(proc)

        if not _wait_for_ports(list(PORTS.values())):
            raise RuntimeError(
                f"MCP servers did not come up on ports {list(PORTS.values())}"
                + (f"; see {log_path}" if log_path else "")
            )
        yield dict(URLS)
    finally:
        for p in started:
            p.terminate()
        for p in started:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        if log is not subprocess.DEVNULL:
            log.close()
