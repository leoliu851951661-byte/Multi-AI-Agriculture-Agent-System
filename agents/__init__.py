"""Agriculture agent engine.

See agents/DESIGN.md for the authoritative function document. Public surface:
  * engine     — Role, Memory, DefensePolicy, ToolCall, FinalAnswer, BaseAgent
  * gemini     — GeminiActor (the production actor)
  * mcp_client — ToolSpec, HttpMcpToolProvider (MCP client over HTTP)
  * roles      — CROP_ROLE (and future role configs)
  * watcher    — Watcher (plain-code change notifier, no LLM)
"""
from .engine import (
    Actor,
    BaseAgent,
    Decision,
    DefensePolicy,
    FinalAnswer,
    Memory,
    Role,
    ToolCall,
    ToolProvider,
)
from .mcp_client import HttpMcpToolProvider, ToolSpec

__all__ = [
    "Actor",
    "BaseAgent",
    "Decision",
    "DefensePolicy",
    "FinalAnswer",
    "Memory",
    "Role",
    "ToolCall",
    "ToolProvider",
    "HttpMcpToolProvider",
    "ToolSpec",
]
