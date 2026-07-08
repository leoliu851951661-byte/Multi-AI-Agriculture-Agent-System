"""Launch one agent as a REAL LLM agent behind an A2A endpoint.

    python -m agents.server --role crop
    python -m agents.server --role manager --provider openai --model gpt-4o

Wires the pieces built so far into a live agent process:
  * the configured actor (Gemini or OpenAI, via agents.actors) -> the brain
  * HttpMcpToolProvider (if the role has tools) -> its MCP tools
  * send_message_to_agent tool          -> the A2A seam (talk to peers)
  * AgentTrace                          -> logs/agent_<name>.*.jsonl
  * a2a_comm server                     -> receives peer/task messages

The LLM backend is chosen by --provider / --model, else AGENT_PROVIDER /
AGENT_MODEL in .env, else the default (see agents.actors). When a message
arrives, the agent runs its full decide->act loop (LLM + MCP + messaging) and
logs everything. Runs are serialized by a lock so one shared memory is never
mutated by two messages at once.

Prereq for a role WITH MCP tools (e.g. crop): start the MCP servers first ->
    python serve_mcp.py
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import sys

import uvicorn

try:  # load GEMINI_API_KEY from a git-ignored .env, like the other entry points
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import serving  # repo-root module: MCP URLs + port_open (available on sys.path)

from agents.actors import DEFAULT_PROVIDER, make_actor, resolve
from agents.engine import BaseAgent, EndTurn, SendMessage, ToolCall
from agents.mcp_client import HttpMcpToolProvider, ToolSpec
from agents.roles import ROLES
from agents.trace import AgentTrace
from a2a_comm.client import A2AClient
from a2a_comm.registry import HOST, agent_port, agent_url, allowed_peers
from a2a_comm.server import build_app

MCP_PORTS = (9101, 9102)


class NoTools:
    """ToolProvider for roles with no MCP tools (e.g. the manager)."""

    def list_specs(self) -> list[ToolSpec]:
        return []

    async def call(self, name: str, args: dict) -> dict:
        raise KeyError(f"tool not available to this agent: {name}")


class AgentPeers:
    """Peers adapter: binds the A2A client to this agent's own name.

    Conforms to the engine's Peers protocol. Messaging lives HERE — completely
    separate from the MCP ToolProvider (tools investigate; peers communicate).
    """

    def __init__(self, self_name: str, a2a: A2AClient, names: list[str]):
        """Wire the adapter.

        Args:
            self_name: This agent's name (the `from` on outgoing messages).
            a2a: The shared A2A client.
            names: The agents this one may message.
        """
        self._self = self_name
        self._a2a = a2a
        self._names = names

    def names(self) -> list[str]:
        """The registered peer names offered to the LLM."""
        return list(self._names)

    async def send(self, to: str, content: str) -> None:
        """Deliver a message to `to`, attributed to this agent.

        Raises:
            ValueError: If `to` is not a registered peer.
        """
        if to not in self._names:
            raise ValueError(f"unknown agent '{to}'; valid recipients: {self._names}")
        await self._a2a.send(self._self, to, content)


async def run_agent(role, provider: str | None = None, model: str | None = None) -> None:
    """Bring up one agent process: tools, brain, A2A server, logging.

    Args:
        role: The Role to run (from agents.roles.ROLES).
        provider: LLM backend ("gemini"/"openai"); None -> AGENT_PROVIDER env or default.
        model: Model id; None -> AGENT_MODEL env or the provider's default.
    """
    if role.allow_tools:  # this role needs MCP; make sure the servers are up
        down = [p for p in MCP_PORTS if not serving.port_open(p)]
        if down:
            print(f"MCP servers are not running on ports {down}. Start them first:\n"
                  f"    python serve_mcp.py", file=sys.stderr)
            return

    provider, model = resolve(provider, model)  # arg > env > default

    # Surface the SDKs' INFO-level retry lines so a provider "high demand" (503)
    # backoff is visible as it happens — the same "busy" view as check_mcp_http.py.
    logging.basicConfig(level=logging.WARNING, format="  %(name)s: %(message)s")
    logging.getLogger("google_genai").setLevel(logging.INFO)
    logging.getLogger("openai").setLevel(logging.INFO)

    async with contextlib.AsyncExitStack() as stack:
        mcp = None
        if role.allow_tools:
            mcp = await stack.enter_async_context(
                HttpMcpToolProvider(serving.URLS, allow=set(role.allow_tools)))

        a2a = A2AClient()
        stack.push_async_callback(a2a.close)

        # Narrate each step live so a slow/retrying model call never looks hung,
        # and you can watch what the model decides at each turn.
        def on_start(step: int) -> None:
            print(f"[{role.name}] step {step}: asking {provider} ...", flush=True)

        def on_end(step: int, decision, elapsed: float) -> None:
            if isinstance(decision, ToolCall):
                print(f"[{role.name}] step {step} -> tool: "
                      f"{decision.name}({decision.args})  [{elapsed:.1f}s]", flush=True)
            elif isinstance(decision, SendMessage):
                print(f"[{role.name}] step {step} -> SEND to '{decision.to}' "
                      f"(ends turn)  [{elapsed:.1f}s]", flush=True)
            elif isinstance(decision, EndTurn):
                print(f"[{role.name}] step {step} -> end_turn (explicit stop)"
                      f"  [{elapsed:.1f}s]", flush=True)
            else:
                print(f"[{role.name}] step {step} -> thought (self-talk, "
                      f"continues)  [{elapsed:.1f}s]", flush=True)

        actor = make_actor(provider, model)
        tools = mcp if mcp is not None else NoTools()  # MCP only — no messaging here
        peers = AgentPeers(role.name, a2a, allowed_peers(role.name))
        agent = BaseAgent(role, actor, tools, trace=AgentTrace(role.name),
                          peers=peers, on_step_start=on_start, on_step_end=on_end)
        lock = asyncio.Lock()  # one run at a time over the shared memory

        async def handle(text: str, sender: str) -> None:
            print(f"\n[{role.name}] === new message from '{sender}' ===", flush=True)
            async with lock:
                answer = await agent.run(text, speaker=sender)
            print(f"\n[{role.name}] turn ended; outcome:\n{answer}\n"
                  f"[{role.name}] ==============================\n", flush=True)

        app = build_app(role.name, handle)
        config = uvicorn.Config(app, host=HOST, port=agent_port(role.name), log_level="warning")
        print(f"[{role.name}] REAL agent ({provider}/{model}) on {agent_url(role.name)}", flush=True)
        print(f"[{role.name}] mcp tools: {[s.name for s in tools.list_specs()]}"
              f" | peers: {peers.names()}", flush=True)
        print(f"[{role.name}] logging to logs/agent_{role.name}.conversation.jsonl "
              f"+ .memory.jsonl", flush=True)
        await uvicorn.Server(config).serve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one agent as a real LLM A2A endpoint.")
    parser.add_argument("--role", required=True, choices=sorted(ROLES),
                        help="which role to run")
    parser.add_argument("--provider", choices=["gemini", "openai"], default=None,
                        help=f"LLM backend; overrides AGENT_PROVIDER env "
                             f"(default: {DEFAULT_PROVIDER})")
    parser.add_argument("--model", default=None,
                        help="model id; overrides AGENT_MODEL env / the provider default")
    args = parser.parse_args()
    try:
        asyncio.run(run_agent(ROLES[args.role], provider=args.provider, model=args.model))
    except KeyboardInterrupt:
        print(f"\n[{args.role}] stopped.")


if __name__ == "__main__":
    main()
