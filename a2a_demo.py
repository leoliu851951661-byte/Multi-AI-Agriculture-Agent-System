"""Hands-on A2A demo — run agents as servers and send messages between them.

Pure A2A: no LLM, no MCP, no API key. Each "agent" is just a server whose handler
prints what it receives (with the sender's name) and can auto-reply to the sender,
so you can watch a real agent-to-agent round-trip over the a2a-sdk.

Registered agents (name -> port): run `python a2a_demo.py names` to list them.

--------------------------------------------------------------------------------
QUICK START — one-way (2 terminals)
    # terminal 1: start the crop agent, listening
    python a2a_demo.py serve crop
    # terminal 2: send it a message as "manager"
    python a2a_demo.py send manager crop "check the greenhouse"
  -> terminal 1 prints the message it received, attributed to 'manager'.

FULL ROUND-TRIP — two-way (3 terminals)
    python a2a_demo.py serve manager        # terminal 1
    python a2a_demo.py serve crop           # terminal 2 (auto-replies to sender)
    python a2a_demo.py send manager crop "check the greenhouse"   # terminal 3
  -> crop receives, replies back to manager; manager's terminal prints the reply.
     (Auto-replies are one hop only, so the two agents don't ping-pong forever.)

Use `serve <name> --no-reply` for a receiver that only listens, never replies.
Ctrl+C stops a server. Free the ports later with:  python clean_logs.py  is
unrelated — for stuck ports see serve_mcp / Stop-Process on the agent's port.
"""
from __future__ import annotations

import argparse
import asyncio
import sys

from a2a_comm import registry
from a2a_comm.client import A2AClient
from a2a_comm.server import serve

# Marks an auto-reply so a reply is never itself replied to (prevents ping-pong).
_REPLY_MARKER = "[auto-reply]"


def _make_handler(self_name: str, reply: bool):
    """Build the incoming-message handler for a served agent.

    Args:
        self_name: The agent this handler belongs to.
        reply: If True, auto-reply once to the sender (when the sender is a known
            agent and the message is not itself an auto-reply).

    Returns:
        An async `(text, sender) -> None` handler.
    """
    client = A2AClient()

    async def handle(text: str, sender: str) -> None:
        print(f"\n[{self_name}] <- from '{sender}': {text}", flush=True)
        should_reply = (
            reply
            and not text.startswith(_REPLY_MARKER)   # don't reply to a reply
            and sender != self_name                  # don't reply to yourself
            and sender in registry.AGENT_PORTS        # only if we can reach the sender
        )
        if should_reply:
            note = f"{_REPLY_MARKER} {self_name} received your message ({len(text)} chars)."
            try:
                await client.send(self_name, sender, note)
                print(f"[{self_name}] -> replied to '{sender}'", flush=True)
            except Exception as exc:
                print(f"[{self_name}] could not reply to '{sender}': {exc} "
                      f"(is '{sender}' running a server?)", flush=True)

    return handle


def cmd_serve(args: argparse.Namespace) -> None:
    """Run an agent's A2A server (blocking) until Ctrl+C."""
    if args.name not in registry.AGENT_PORTS:
        print(f"Unknown agent '{args.name}'. Known: {list(registry.AGENT_PORTS)}")
        sys.exit(1)
    print(f"Starting '{args.name}' "
          f"(auto-reply {'OFF' if args.no_reply else 'ON'}). Ctrl+C to stop.")
    serve(args.name, _make_handler(args.name, reply=not args.no_reply))


def cmd_send(args: argparse.Namespace) -> None:
    """Send one message from `sender` to `to`, then exit."""
    if args.to not in registry.AGENT_PORTS:
        print(f"Unknown recipient '{args.to}'. Known: {list(registry.AGENT_PORTS)}")
        sys.exit(1)

    async def go() -> None:
        client = A2AClient()
        try:
            ack = await client.send(args.sender, args.to, args.text)
            print(ack)
        except Exception as exc:
            print(f"send failed: {exc}  (is '{args.to}' running? "
                  f"start it with: python a2a_demo.py serve {args.to})")
            sys.exit(1)
        finally:
            await client.close()

    asyncio.run(go())


def cmd_names(_: argparse.Namespace) -> None:
    """Print the registered agents and their ports."""
    print("Registered agents (name -> url):")
    for name in registry.AGENT_PORTS:
        print(f"  {name:20} {registry.agent_url(name)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hands-on A2A demo.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="run an agent server (blocking)")
    p_serve.add_argument("name", help="agent name (see `names`)")
    p_serve.add_argument("--no-reply", action="store_true",
                         help="only listen; do not auto-reply to the sender")
    p_serve.set_defaults(func=cmd_serve)

    p_send = sub.add_parser("send", help="send one message between agents")
    p_send.add_argument("sender", help="the FROM name (attributed on the message)")
    p_send.add_argument("to", help="the recipient agent name")
    p_send.add_argument("text", help="the message text")
    p_send.set_defaults(func=cmd_send)

    p_names = sub.add_parser("names", help="list registered agents")
    p_names.set_defaults(func=cmd_names)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
