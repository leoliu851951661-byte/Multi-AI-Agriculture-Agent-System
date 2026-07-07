"""Check the Crop agent uses MCP over a real network connection (HTTP/port).

Talks to the servers started by serve_mcp.py over http://127.0.0.1:<port>/mcp.
Proves the networked path in three steps:
  1. connect over HTTP + list granted tools   (protocol handshake over the port)
  2. directly call one tool over HTTP          (a real request/response over the port)
  3. run the Crop agent                         (Gemini if a key is set, else a
                                                 scripted fake actor) and report
                                                 which MCP tools it called.

FIRST start the servers in another terminal:
    .venv\\Scripts\\python.exe serve_mcp.py

Then run this:
    .venv\\Scripts\\python.exe check_mcp_http.py
"""
import asyncio
import logging
import pathlib
import socket
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "mcp_servers"))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import os

from agents.engine import BaseAgent
from agents.roles import CROP_ROLE
from agents.mcp_client import HttpMcpToolProvider

URLS = {
    "local": "http://127.0.0.1:9101/mcp",
    "external": "http://127.0.0.1:9102/mcp",
}

TASK = (
    "Check the greenhouse: what leaf symptoms and pests are currently observed on "
    "the tomato plants? Use your tools to look up the real data, then give a short "
    "assessment and safe next steps. And what you know from the tools?"
)


def gemini_actor_or_none():
    """Return a GeminiActor if a key is set, else None (skip the agent step)."""
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        from agents.gemini import GeminiActor
        return GeminiActor()
    return None


def _port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    """Return True if a TCP connection to host:port succeeds."""
    try:
        with socket.create_connection((host, port), timeout):
            return True
    except OSError:
        return False


def _preflight_ok() -> bool:
    """Check the servers are reachable before touching the async MCP client.

    Doing this first turns a 'server not started' situation into one clean line
    instead of a noisy async-teardown traceback.
    """
    down = [(h, p) for (h, p) in [("127.0.0.1", 9101), ("127.0.0.1", 9102)] if not _port_open(h, p)]
    if down:
        print("Cannot reach MCP server(s):", [f"{h}:{p}" for h, p in down])
        print("The servers aren't running. Either:")
        print("  1) one command:      .venv\\Scripts\\python.exe run_http_check.py")
        print("  2) or start servers in ANOTHER terminal first:")
        print("        .venv\\Scripts\\python.exe serve_mcp.py")
        print("     then re-run:  .venv\\Scripts\\python.exe check_mcp_http.py")
        return False
    return True


class _EchoingAgent(BaseAgent):
    """BaseAgent that narrates each step live, so a slow LLM never looks hung."""

    async def run(self, incoming: str) -> str:
        self.on_message_observed(incoming)
        self.memory.add_user(incoming)
        for step in range(1, self.max_steps + 1):
            t0 = time.monotonic()
            print(f"  [step {step}/{self.max_steps}] asking Gemini ...", flush=True)
            decision = await self.actor.decide(
                self.system_prompt(), self.memory.turns(), self.tools.list_specs(),
            )
            took = time.monotonic() - t0
            from agents.engine import ToolCall  # local import keeps top clean
            if isinstance(decision, ToolCall):
                print(f"  [step {step}] -> tool {decision.name}({decision.args})  [{took:.1f}s]",
                      flush=True)
                self.memory.add_tool_call(decision.name, decision.args, decision.provider_raw)
                try:
                    result = await self.tools.call(decision.name, decision.args)
                except Exception as exc:
                    result = {"error": str(exc)}
                self.memory.add_tool_result(decision.name, result)
                continue
            print(f"  [step {step}] -> final answer  [{took:.1f}s]", flush=True)
            self.memory.add_assistant(decision.text)
            return decision.text
        return "(max steps reached without a final answer)"


async def main() -> None:
    async with HttpMcpToolProvider(URLS, allow=set(CROP_ROLE.allow_tools)) as tools:
        print("STEP 1: connected over HTTP. Granted tools:",
              sorted(s.name for s in tools.list_specs()))

        print("\nSTEP 2: direct tool call over the port:")
        data = await tools.call("get_leaf_symptoms", {"field": "greenhouse-1"})
        print("  get_leaf_symptoms ->", data)
        network_ok = bool(data)

        actor = gemini_actor_or_none()
        if actor is None:
            print("\nSTEP 3: skipped (no Gemini key). Steps 1-2 already prove MCP over the network.")
        else:
            print("\nSTEP 3: running the Crop agent with Gemini (real LLM) ...")
            print("  (each agent step is one Gemini call; on 503 'high demand' the SDK")
            print("   retries up to 6x with backoff — watch the retry lines below)")
            # Surface the SDK's INFO-level retry messages so waiting is visible.
            logging.basicConfig(level=logging.WARNING, format="  %(name)s: %(message)s")
            logging.getLogger("google_genai").setLevel(logging.INFO)
            agent = _EchoingAgent(role=CROP_ROLE, actor=actor, tools=tools)
            answer = await agent.run(TASK)
            calls = [m["name"] for m in agent.memory.turns() if m.get("role") == "tool_call"]
            print("  MCP tool calls the agent made:", calls or "(none)")
            print("\n  Answer:\n" + answer)

        print("\n" + "-" * 60)
        print("RESULT: PASS - MCP works over the network." if network_ok
              else "RESULT: FAIL - direct tool call returned no data.")


if __name__ == "__main__":
    if not _preflight_ok():
        sys.exit(1)
    try:
        asyncio.run(main())
    except Exception as exc:
        print(f"\nCONNECTION ERROR: {exc}")
        sys.exit(1)
