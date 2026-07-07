"""Watcher agent — plain code, NO LLM (DESIGN.md §6).

Polls a fixed set of MCP read-tools on an interval, diffs each snapshot against
the previous one, and calls `notify` when something changed. LLM-free by design:
the task needs no reasoning, must never hallucinate a change, and must be cheap
enough to run every minute.

The `notify` callback is the pluggable seam. In v1 it logs (or a test callback
captures it); in the A2A phase it becomes "send a message to the other agents",
with no change to this file.
"""
from __future__ import annotations

import asyncio
import sys


class Watcher:
    """Polls MCP tools and reports changes via a pluggable notifier."""

    def __init__(self, tools, watch_tools: dict[str, dict], notify,
                 interval: float = 60.0, name: str = "watcher"):
        """Configure the watcher.

        Args:
            tools: An entered HttpMcpToolProvider (or anything with an async
                `call(name, args)`).
            watch_tools: Mapping of tool name -> args dict to poll it with,
                e.g. {"get_humidity": {"location": "greenhouse-1"}}.
            notify: async callable `(changes: dict) -> None` invoked when a poll
                finds changes. `changes` maps each changed tool name to
                {"old": <prev result>, "new": <current result>}.
            interval: Seconds between polls (60 = "every minute").
            name: Label for log lines.
        """
        self._tools = tools
        self._watch = watch_tools
        self._notify = notify
        self._interval = interval
        self._name = name
        self._prev: dict[str, dict] | None = None  # last snapshot; None = no baseline yet

    async def poll_once(self) -> dict:
        """Poll every watched tool once and return what changed since last poll.

        A tool that errors records `{"error": ...}` as its reading (so a
        transient failure is just a "change", not a crash). The first poll sets
        the baseline and reports nothing.

        Returns:
            {tool: {"old": <prev>, "new": <current>}} for changed tools; empty
            on the first poll or when nothing changed.
        """
        snapshot: dict[str, dict] = {}
        for tool, args in self._watch.items():
            try:
                snapshot[tool] = await self._tools.call(tool, args)
            except Exception as exc:
                snapshot[tool] = {"error": str(exc)}

        if self._prev is None:  # first poll -> baseline only
            self._prev = snapshot
            return {}

        changes = {
            tool: {"old": self._prev.get(tool), "new": new}
            for tool, new in snapshot.items()
            if new != self._prev.get(tool)
        }
        self._prev = snapshot
        return changes

    async def run(self, stop: asyncio.Event) -> None:
        """Poll on the interval until `stop` is set, notifying on each change.

        Notify errors are logged, never fatal — a broken notifier must not stop
        the watch loop.

        Args:
            stop: An asyncio.Event; when set, the loop exits after the current
                sleep (or immediately, if set during the sleep).
        """
        while not stop.is_set():
            changes = await self.poll_once()
            if changes:
                try:
                    await self._notify(changes)
                except Exception as exc:  # a broken notifier must not kill the watch
                    print(f"[{self._name}] notify failed: {exc}", file=sys.stderr, flush=True)
            # Wait `interval`, but wake early if asked to stop.
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._interval)
            except asyncio.TimeoutError:
                pass
