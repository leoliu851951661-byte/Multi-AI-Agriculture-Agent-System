"""MCP tool provider — the MCP *client* side, over streamable-HTTP (DESIGN.md §4).

Connects to one or more MCP servers on ports, lists their tools, applies this
agent's access-grant filter, and exposes a uniform interface the engine uses:
  * list_specs() -> the granted tools (name/description/schema) for the LLM
  * call(name, args) -> run a granted tool and return its parsed result

Access control lives HERE: ungranted tools are never listed, so the LLM never
sees them. Logic carried over verbatim from the previous `tools.py`, which had
no defects — this file is unchanged in behavior, only renamed for clarity.
"""
from __future__ import annotations

import json
from contextlib import AsyncExitStack
from dataclasses import dataclass

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


@dataclass
class ToolSpec:
    """Neutral, MCP-agnostic description of one callable tool.

    Attributes:
        name: Tool identifier used to invoke it.
        description: Human/LLM-readable summary (from the tool's docstring).
        schema: JSON-schema of the tool's arguments (MCP inputSchema); maps
            directly onto an LLM function's parameter schema.
    """
    name: str
    description: str
    schema: dict


class HttpMcpToolProvider:
    """Async context manager holding live streamable-HTTP MCP sessions.

    Dials each server by URL, filters to the agent's granted tools, and lets the
    engine list/call them. The one boundary between the agent's brain and the
    MCP world; the transport lives here, not in the engine.
    """

    def __init__(self, urls: dict[str, str], allow: set[str] | None = None):
        """Configure (but do not yet connect) the provider for one agent.

        Args:
            urls: Mapping of a short server label to its MCP endpoint URL,
                e.g. {"local": "http://127.0.0.1:9101/mcp"}.
            allow: The set of tool names this agent is granted. Tools not in the
                set are never listed or callable. None grants every tool.
        """
        self._urls = urls
        self._allow = allow
        self._stack: AsyncExitStack | None = None
        self._sessions: dict[str, ClientSession] = {}   # server label -> session
        self._route: dict[str, str] = {}                # tool name -> server label
        self._specs: list[ToolSpec] = []

    async def __aenter__(self) -> "HttpMcpToolProvider":
        """Open a streamable-HTTP session to each URL and register its tools.

        Returns:
            The ready provider, for use as `async with ... as tools`.
        """
        self._stack = AsyncExitStack()
        for label, url in self._urls.items():
            read, write, _ = await self._stack.enter_async_context(streamable_http_client(url))
            session = await self._stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self._sessions[label] = session
            listing = await session.list_tools()
            for tool in listing.tools:
                if self._allow is not None and tool.name not in self._allow:
                    continue  # not granted -> never exposed
                self._route[tool.name] = label
                self._specs.append(ToolSpec(
                    name=tool.name,
                    description=tool.description or "",
                    schema=tool.inputSchema or {},
                ))
        return self

    async def __aexit__(self, *exc) -> None:
        """Close all open MCP sessions."""
        if self._stack is not None:
            await self._stack.aclose()

    def list_specs(self) -> list[ToolSpec]:
        """Return a copy of the tools granted to this agent."""
        return list(self._specs)

    async def call(self, name: str, args: dict) -> dict:
        """Invoke a granted tool and return its parsed result.

        Args:
            name: The tool to call; must be granted to this agent.
            args: Named arguments matching the tool's schema.

        Returns:
            The tool's result as a plain dict.

        Raises:
            KeyError: If `name` is unknown or was not granted to this agent.
        """
        label = self._route.get(name)
        if label is None:
            raise KeyError(f"tool not available to this agent: {name}")
        result = await self._sessions[label].call_tool(name, args)
        return self._parse(result)

    @staticmethod
    def _parse(result) -> dict:
        """Normalise an MCP call result into a plain dict.

        Returns:
            Parsed JSON when possible, {"text": ...} for non-JSON text, or {} if
            there is no content.
        """
        structured = getattr(result, "structuredContent", None)
        if structured:
            return structured
        if result.content and hasattr(result.content[0], "text"):
            text = result.content[0].text
            try:
                return json.loads(text)
            except (ValueError, TypeError):
                return {"text": text}
        return {}
