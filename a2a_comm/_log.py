"""Logging for inter-agent (A2A) messages — the who-told-whom trail.

Every message sent between agents is recorded at one choke point
(A2AClient.send) as a single JSON line in logs/a2a.jsonl, and echoed to stderr.
This is the clean, first-class record of agent-to-agent traffic (the sender's
memory only holds it inside a send_message_to_agent tool_call, and the
conversation log doesn't show it at all).

Mirrors mcp_servers/_log.py in shape.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import sys

LOG_DIR = pathlib.Path(__file__).resolve().parents[1] / "logs"
LOG_PATH = LOG_DIR / "a2a.jsonl"

_ECHO_MAX = 300  # truncate the terminal echo; full content still goes to the log


def log_message(sender: str, recipient: str, content: str) -> None:
    """Record one agent-to-agent message (file + terminal).

    Args:
        sender: The agent sending the message.
        recipient: The agent it is sent to.
        content: The message text.
    """
    LOG_DIR.mkdir(exist_ok=True)
    record = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "from": sender,
        "to": recipient,
        "content": content,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    echo = content if len(content) <= _ECHO_MAX else content[:_ECHO_MAX] + " ...(truncated)"
    print(f"[A2A] {sender} -> {recipient}: {echo}", file=sys.stderr, flush=True)
