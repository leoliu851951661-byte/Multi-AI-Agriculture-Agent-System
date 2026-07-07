"""One command: start the MCP servers, run the HTTP client check, stop them.

No two-terminal juggling. This spawns the two MCP servers on ports 9101/9102,
waits until they're actually accepting connections, runs check_mcp_http.py
against them, then shuts the servers down.

Run:
    .venv\\Scripts\\python.exe run_http_check.py

Server output goes to logs/serve_http.log (check there if servers fail to start).
"""
import pathlib
import socket
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
PY = sys.executable
PORTS = {"local": 9101, "external": 9102}
HOST = "127.0.0.1"


def _port_open(port: int, timeout: float = 0.5) -> bool:
    """Return True if HOST:port accepts a TCP connection."""
    try:
        with socket.create_connection((HOST, port), timeout):
            return True
    except OSError:
        return False


def _wait_for_ports(ports, timeout: float = 20.0) -> bool:
    """Block until every port is open, or timeout expires.

    Returns:
        True if all ports came up in time, else False.
    """
    deadline = time.time() + timeout
    for port in ports:
        while not _port_open(port):
            if time.time() > deadline:
                return False
            time.sleep(0.3)
    return True


def main() -> None:
    (ROOT / "logs").mkdir(exist_ok=True)
    log = open(ROOT / "logs" / "serve_http.log", "w")

    print(f"Starting MCP servers on ports {list(PORTS.values())} ...")
    procs = [
        subprocess.Popen([PY, str(ROOT / "serve_mcp.py"), which], stdout=log, stderr=log)
        for which in PORTS
    ]
    try:
        if not _wait_for_ports(list(PORTS.values())):
            print("Servers did not come up in time. See logs/serve_http.log")
            return
        print("Servers ready. Running client check over HTTP:\n")
        subprocess.run([PY, str(ROOT / "check_mcp_http.py")])
    finally:
        print("\nStopping servers...")
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        log.close()


if __name__ == "__main__":
    main()
