"""Run the MCP servers as real HTTP services on ports (streamable-HTTP).

This is the networked topology: each server is its own process listening on a
port, so an agent/client connects over the network — locally on 127.0.0.1, but
the same setup would work across the internet.

  local_farm_sensors -> http://127.0.0.1:9101/mcp
  external_services  -> http://127.0.0.1:9102/mcp

Usage (PowerShell) — start BOTH (spawns one child process per server):
    .venv\\Scripts\\python.exe serve_mcp.py

Then, in ANOTHER terminal, run the client:
    .venv\\Scripts\\python.exe check_mcp_http.py

(Internally, `serve_mcp.py local` / `serve_mcp.py external` run a single server;
the no-arg form just launches both for you.) Ctrl+C stops them.
"""
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "mcp_servers"))

PORTS = {"local": 9101, "external": 9102}
HOST = "127.0.0.1"


def serve_one(which: str) -> None:
    """Serve a single MCP server over streamable-HTTP on its port.

    Args:
        which: "local" or "external".
    """
    import local_farm_sensors
    import external_services

    server = {"local": local_farm_sensors.mcp, "external": external_services.mcp}[which]
    server.settings.host = HOST
    server.settings.port = PORTS[which]
    print(f"[{which}] serving on http://{HOST}:{PORTS[which]}/mcp  (Ctrl+C to stop)")
    server.run(transport="streamable-http")


def serve_both() -> None:
    """Spawn one child process per server and wait for them."""
    procs = [subprocess.Popen([sys.executable, __file__, which]) for which in PORTS]
    print(f"Started {len(procs)} MCP servers on ports {list(PORTS.values())}. Ctrl+C to stop.")
    try:
        for p in procs:
            p.wait()
    except KeyboardInterrupt:
        print("\nStopping servers...")
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in PORTS:
        serve_one(sys.argv[1])
    else:
        serve_both()
