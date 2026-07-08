"""Agriculture agent engine.

See agents/DESIGN.md for the authoritative function document. Public surface:
  * engine     — Role, Memory, DefensePolicy, decisions (ToolCall/SendMessage/
                 Thought/EndTurn), BaseAgent
  * gemini     — GeminiActor (the production actor)
  * mcp_client — ToolSpec, HttpMcpToolProvider (MCP client over HTTP)
  * roles      — CROP_ROLE (and future role configs)
  * watcher    — Watcher (plain-code change notifier, no LLM)
"""
from .engine import (
    END_TURN_TOOL,
    SEND_MESSAGE_TOOL,
    Actor,
    BaseAgent,
    Decision,
    DefensePolicy,
    EndTurn,
    Memory,
    Peers,
    Role,
    SendMessage,
    Thought,
    ToolCall,
    ToolProvider,
)
from .mcp_client import HttpMcpToolProvider, ToolSpec

__all__ = [
    "END_TURN_TOOL",
    "SEND_MESSAGE_TOOL",
    "Actor",
    "BaseAgent",
    "Decision",
    "DefensePolicy",
    "EndTurn",
    "Memory",
    "Peers",
    "Role",
    "SendMessage",
    "Thought",
    "ToolCall",
    "ToolProvider",
    "HttpMcpToolProvider",
    "ToolSpec",
]
