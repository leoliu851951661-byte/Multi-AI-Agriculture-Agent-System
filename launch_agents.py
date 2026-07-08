"""Launch the whole system in one command: MCP servers + farmer inbox + agents.

Brings up, in order and each as its own process:
  * MCP servers        local_farm_sensors :9101, external_services :9102
  * farmer inbox       PLAIN CODE, no LLM  :9200  (the human's endpoint —
                       receives the manager's final answers and prints them)
  * manager agent      real LLM agent  :9201  (delegates via A2A)
  * crop agent         real LLM agent  :9202  (MCP tools + A2A)

The farmer is NOT an agent with a brain: it is the requester's mailbox. It talks
only with the manager (see a2a_comm.registry.allowed_peers), and only the
manager may message it back.

The LLM backend is chosen by AGENT_PROVIDER in .env (gemini | openai); each agent
loads the matching key itself (GEMINI_API_KEY or OPENAI_API_KEY).

All output is interleaved in this terminal, prefixed by process name. Ctrl+C here
stops everything.

Then, IN ANOTHER TERMINAL, ask as the farmer:
    python a2a_demo.py send farmer manager "Tomato leaves have yellow spots and curling; humidity ~88% for 5 days."

The manager's final answer arrives back HERE, printed by the farmer inbox.
Watch logs/a2a.jsonl for the message chain and logs/agent_<name>.*.jsonl for traces.
"""
from __future__ import annotations

import functools
import subprocess
import sys
import time

import serving  # port_open + _wait_for_ports live here

# Flush our own status lines immediately — stdout is block-buffered when piped,
# which would otherwise hide the banner until the buffer fills.
print = functools.partial(print, flush=True)  # noqa: A001 (intentional shadow)

PY = sys.executable
MCP_PORTS = [9101, 9102]
AGENT_PORTS = [9200, 9201, 9202]  # farmer inbox + the two LLM agents

# (label, command). MCP servers first — the crop agent refuses to start if its
# MCP ports are down, so we wait for them before launching the agents.
MCP_SERVERS = [
    ("mcp-local", [PY, "serve_mcp.py", "local"]),
    ("mcp-external", [PY, "serve_mcp.py", "external"]),
]
AGENTS = [
    # farmer = plain-code inbox (a2a_demo echo listener), NO LLM, no key needed
    ("farmer", [PY, "a2a_demo.py", "serve", "farmer", "--no-reply"]),
    ("manager", [PY, "-m", "agents.server", "--role", "manager"]),
    ("crop", [PY, "-m", "agents.server", "--role", "crop"]),
]


def _wait(ports: list[int], timeout: float = 25.0) -> bool:
    """Block until every port is accepting, or timeout."""
    deadline = time.time() + timeout
    for port in ports:
        while not serving.port_open(port):
            if time.time() > deadline:
                return False
            time.sleep(0.3)
    return True


def _busy(ports: list[int]) -> list[int]:
    """Return the subset of `ports` already in use."""
    return [p for p in ports if serving.port_open(p)]


def main() -> None:
    busy = _busy(MCP_PORTS + AGENT_PORTS)
    if busy:
        print(f"Ports already in use: {busy}. Stop whatever is on them first "
              f"(orphaned servers?) and re-run.")
        print("  PowerShell: Get-NetTCPConnection -LocalPort "
              f"{','.join(map(str, busy))} | ForEach-Object {{ Stop-Process -Id $_.OwningProcess -Force }}")
        sys.exit(1)

    procs: list[tuple[str, subprocess.Popen]] = []
    try:
        # 1) MCP servers, then wait for their ports.
        for label, cmd in MCP_SERVERS:
            procs.append((label, subprocess.Popen(cmd)))
        print(f"Starting MCP servers on {MCP_PORTS} ...")
        if not _wait(MCP_PORTS):
            print("MCP servers did not come up in time. Aborting.")
            raise SystemExit(1)

        # 2) The two agents, then wait for their ports.
        for label, cmd in AGENTS:
            procs.append((label, subprocess.Popen(cmd)))
        print(f"Starting agents on {AGENT_PORTS} ...")
        if not _wait(AGENT_PORTS):
            print("Agents did not come up in time (the selected provider's API key "
                  "must be in .env — GEMINI_API_KEY or OPENAI_API_KEY). Aborting.")
            raise SystemExit(1)

        print("\n" + "=" * 70)
        print("System is UP:")
        print("  farmer   http://127.0.0.1:9200   (plain-code inbox, no LLM)")
        print("  manager  http://127.0.0.1:9201   (LLM)")
        print("  crop     http://127.0.0.1:9202   (LLM + MCP tools)")
        print("\nIn ANOTHER terminal, ask as the farmer:")
        print('  python a2a_demo.py send farmer manager "Tomato leaves have yellow '
              'spots; humidity ~88% for 5 days."')
        print("\nThe manager's final answer arrives back HERE ([farmer] lines).")
        print("Ctrl+C here stops everything.")
        print("=" * 70 + "\n")

        # Wait until any child exits or the user interrupts.
        while True:
            for label, p in procs:
                if p.poll() is not None:
                    print(f"[{label}] exited (code {p.returncode}); shutting down the rest.")
                    raise SystemExit(1)
            time.sleep(0.5)

    except (KeyboardInterrupt, SystemExit):
        print("\nStopping all processes ...")
    finally:
        for label, p in procs:
            if p.poll() is None:
                p.terminate()
        for label, p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        print("All stopped.")


if __name__ == "__main__":
    main()
