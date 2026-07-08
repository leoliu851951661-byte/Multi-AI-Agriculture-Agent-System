"""A2A client side: send a message to a peer agent by name.

Fire-and-forget from the sender's view: `send_message` returns as soon as the
peer ACKs (milliseconds), NOT when the peer finishes reasoning. The peer's reply,
if any, arrives later as a separate inbound message.

Uses the verified a2a-sdk 1.1.0 API (see a2a_comm/API_NOTES.md).
"""
from __future__ import annotations

import httpx

from a2a.client import Client, ClientConfig, create_client
from a2a.helpers import new_text_message
from a2a.types import Role, SendMessageRequest

from ._log import log_message
from .registry import agent_url


class A2AClient:
    """Sends messages to peer agents, caching one connection per peer."""

    def __init__(self):
        """Create the client (no connections yet; opened lazily per peer)."""
        self._httpx = httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0))
        self._peers: dict[str, Client] = {}

    async def _peer(self, name: str) -> Client:
        """Return a cached A2A Client for `name`, connecting on first use.

        Args:
            name: The peer agent's registered name.

        Returns:
            A ready a2a Client (its agent card fetched once from the well-known
            path).
        """
        if name not in self._peers:
            config = ClientConfig(streaming=False, httpx_client=self._httpx)
            self._peers[name] = await create_client(agent_url(name), client_config=config)
        return self._peers[name]

    async def send(self, sender: str, to: str, content: str) -> str:
        """Deliver `content` to peer `to`, attributed to `sender`.

        Returns as soon as the peer ACKs — it processes the message on its own
        time and replies (if at all) as a separate inbound message.

        Args:
            sender: This agent's name (recorded on the peer as the message's
                source, so the spread stays traceable).
            to: The recipient agent's registered name.
            content: The message text.

        Returns:
            A short delivery note (the peer's ACK is consumed, not its answer).
        """
        log_message(sender, to, content)  # first-class who-told-whom record
        client = await self._peer(to)
        message = new_text_message(content, role=Role.ROLE_USER)
        message.metadata["from"] = sender  # travels to the peer's executor
        request = SendMessageRequest(message=message)
        # Drain the response stream to completion (a single ACK for a non-
        # streaming reply). Consuming fully — rather than breaking early — closes
        # the async generator cleanly and avoids a dangling-dispatcher warning.
        async for _ in client.send_message(request):
            pass
        return f"delivered to {to}"

    async def close(self) -> None:
        """Close all peer connections and the shared HTTP client."""
        for client in self._peers.values():
            try:
                await client.close()
            except Exception:
                pass
        await self._httpx.aclose()
