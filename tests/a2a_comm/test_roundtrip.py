"""Live fire-and-forget round-trip: a2a_comm.server + a2a_comm.client.

Starts a real uvicorn A2A server in-process on a free port and sends it a message
over the real a2a-sdk client. Asserts the three things that matter:
  1. the message is delivered with its text and sender attribution intact,
  2. send() returns BEFORE the receiver's handler finishes (fire-and-forget),
  3. a handler that raises does not take down the server.

No LLM: the handler is a plain async callback.
"""
import asyncio
import socket

import uvicorn

from a2a_comm import registry
from a2a_comm.client import A2AClient
from a2a_comm.server import build_app


def _free_port() -> int:
    """Return an OS-assigned free TCP port on localhost."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _start(app, port):
    """Start a uvicorn server for `app` and wait until it is accepting."""
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    for _ in range(250):                       # up to ~5s for startup
        if server.started:
            break
        await asyncio.sleep(0.02)
    assert server.started, "server did not start"
    return server, task


async def _stop(server, task):
    server.should_exit = True
    await task


def test_fire_and_forget_roundtrip(monkeypatch):
    port = _free_port()
    monkeypatch.setitem(registry.AGENT_PORTS, "crop", port)   # server + client agree on the test port

    async def go():
        received = []
        done = asyncio.Event()

        async def handle(text, sender):
            await asyncio.sleep(0.3)           # simulate slow work; sender must not wait
            received.append((sender, text))
            done.set()

        server, task = await _start(build_app("crop", handle), port)
        try:
            client = A2AClient()
            ack = await client.send("manager", "crop", "check the greenhouse")
            handler_still_running = not done.is_set()   # measured right after send() returns
            await asyncio.wait_for(done.wait(), timeout=5)
            await client.close()
        finally:
            await _stop(server, task)
        return ack, received, handler_still_running

    ack, received, handler_still_running = asyncio.run(go())
    assert ack == "delivered to crop"
    assert received == [("manager", "check the greenhouse")]   # text + sender intact
    assert handler_still_running, "send() blocked until the handler finished — not fire-and-forget"


def test_handler_error_does_not_crash_server(monkeypatch):
    port = _free_port()
    monkeypatch.setitem(registry.AGENT_PORTS, "crop", port)

    async def go():
        first_seen = asyncio.Event()

        async def handle(text, sender):
            first_seen.set()
            raise RuntimeError("boom")         # a failing handler must be contained

        server, task = await _start(build_app("crop", handle), port)
        try:
            client = A2AClient()
            ack1 = await client.send("manager", "crop", "will explode")
            await asyncio.wait_for(first_seen.wait(), timeout=5)
            # server must still accept a second message after the first handler blew up
            ack2 = await client.send("manager", "crop", "still alive?")
            await client.close()
        finally:
            await _stop(server, task)
        return ack1, ack2

    ack1, ack2 = asyncio.run(go())
    assert ack1 == "delivered to crop" and ack2 == "delivered to crop"
