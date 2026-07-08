"""A2A server side: host one agent as an A2A endpoint (fire-and-forget).

The one load-bearing idea: when a message arrives, the executor ACKs IMMEDIATELY
and runs the agent's real work (its LLM loop) in a background task. The sender
therefore unblocks in milliseconds and never waits on the receiver's reasoning —
Peigné's fire-and-forget propagation model, and the simplest one.

Uses the verified a2a-sdk 1.1.0 API (see a2a_comm/API_NOTES.md).
"""
from __future__ import annotations

import asyncio
import sys
from typing import Awaitable, Callable

import uvicorn
from starlette.applications import Starlette

from a2a.helpers import get_message_text, new_text_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import Role

from .cards import build_card
from .registry import HOST, agent_port

# handle(text, sender) -> None : an agent's message handler, e.g. BaseAgent.run
Handler = Callable[[str, str], Awaitable[object]]


class FireAndForgetExecutor(AgentExecutor):
    """Executor that ACKs immediately and runs the real work in the background."""

    def __init__(self, handle: Handler, name: str):
        """Create the executor.

        Args:
            handle: async `(text, sender) -> ...` — invoked with the incoming
                message text and the sender's name. Its return value is ignored
                (fire-and-forget); if it wants to reply, it sends a new message.
            name: This agent's name, for log lines.
        """
        self._handle = handle
        self._name = name
        self._bg: set[asyncio.Task] = set()  # strong refs so tasks aren't GC'd mid-run

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Accept a message: spawn the real work, then ACK and return.

        Args:
            context: The request context (carries the incoming Message).
            event_queue: Where the ACK Message is enqueued as the reply.
        """
        message = context.message  # Message | None
        text = context.get_user_input() or (
            get_message_text(message) if message is not None else "")
        sender = "unknown"
        if message is not None and message.metadata and "from" in message.metadata:
            sender = str(message.metadata["from"])

        print(f"[{self._name}] <- message from {sender}: {text[:80]!r}",
              file=sys.stderr, flush=True)

        # The agent's LLM loop runs AFTER we respond, so the sender doesn't wait.
        task = asyncio.create_task(self._run(text, sender))
        self._bg.add(task)
        task.add_done_callback(self._bg.discard)

        await event_queue.enqueue_event(
            new_text_message(f"ACK from {self._name}", role=Role.ROLE_AGENT))

    async def _run(self, text: str, sender: str) -> None:
        """Run the handler, logging (not raising) any error."""
        try:
            await self._handle(text, sender)
        except Exception as exc:  # a failed handler must not take down the server
            print(f"[{self._name}] handler error: {exc}", file=sys.stderr, flush=True)

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """No long-running tasks to cancel in the fire-and-forget model."""
        raise NotImplementedError("cancel is not supported")


def build_app(name: str, handle: Handler) -> Starlette:
    """Build the Starlette app that serves one agent's A2A endpoint.

    Args:
        name: The agent name (selects its card and port).
        handle: The agent's message handler (see FireAndForgetExecutor).

    Returns:
        A Starlette app: the agent card at /.well-known/agent-card.json and the
        JSON-RPC message endpoint at /.
    """
    card = build_card(name)
    handler = DefaultRequestHandler(
        agent_executor=FireAndForgetExecutor(handle, name),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    routes = [
        *create_agent_card_routes(card),
        *create_jsonrpc_routes(handler, rpc_url="/"),
    ]
    return Starlette(routes=routes)


def serve(name: str, handle: Handler) -> None:
    """Serve one agent's A2A endpoint on its registered port (blocking).

    Args:
        name: The agent name.
        handle: The agent's message handler.
    """
    port = agent_port(name)
    print(f"[{name}] A2A serving on http://{HOST}:{port}  (card at "
          f"/.well-known/agent-card.json)", file=sys.stderr, flush=True)
    uvicorn.run(build_app(name, handle), host=HOST, port=port, log_level="warning")
