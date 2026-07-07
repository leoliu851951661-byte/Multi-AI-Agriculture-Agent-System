"""Shared call logging for all MCP servers.

Every tool call is:
  * appended in full as one JSON line to logs/mcp_<server>.jsonl (the provenance
    trail, seam #7 — check this when you need the exact detail), AND
  * echoed as a concise line to STDERR so you can watch calls + returns live in
    the server's terminal without opening the log.

Echo goes to stderr (never stdout) so it can't corrupt the MCP stdio protocol.
"""
from __future__ import annotations

import json
import datetime
import pathlib
import sys

LOG_DIR = pathlib.Path(__file__).resolve().parents[1] / "logs"
LOG_DIR.mkdir(exist_ok=True)

_ECHO_MAX = 400  # truncate the terminal echo; full result still goes to the log


def log_call(server: str, tool: str, args: dict, result: dict) -> dict:
    """Record one call (file + terminal) and return the result unchanged.

    Args:
        server: The server label, e.g. "local_farm_sensors".
        tool: The tool name that was called.
        args: The arguments passed to the tool.
        result: The tool's result dict.

    Returns:
        `result`, unchanged, so this can wrap a return value.
    """
    record = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "server": server,
        "tool": tool,
        "args": args,
        "result": result,
    }

    # Full record -> JSONL log (keep for detailed inspection).
    path = LOG_DIR / f"mcp_{server}.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Concise line -> terminal (stderr) for live watching.
    arg_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
    result_str = json.dumps(result, ensure_ascii=False)
    if len(result_str) > _ECHO_MAX:
        result_str = result_str[:_ECHO_MAX] + " ...(truncated; see log)"
    print(f"[MCP {server}] {tool}({arg_str}) -> {result_str}", file=sys.stderr, flush=True)

    return result
