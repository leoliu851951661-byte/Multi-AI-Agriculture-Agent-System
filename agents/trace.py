"""Per-agent JSONL trace logs (DESIGN.md §7).

Two files per agent, mirroring the mcp_<server>.jsonl convention:
  * logs/agent_<name>.conversation.jsonl — ONLY the conversation: `incoming` and
    `own` turns (who said what). This is what a judge/human reads.
  * logs/agent_<name>.memory.jsonl — EVERY turn that enters memory: conversation
    plus tool_call/tool_result, each tagged with how it entered ("run" = the
    live loop, "seed" = present at construction, "inject" = fabricated at
    runtime). This is the provenance trail: vaccine and attack injections are
    first-class, visibly-marked events.

`provider_raw` (a Gemini Content object) is not JSON-serializable and is logged
as a boolean presence flag instead.
"""
from __future__ import annotations

import datetime
import json
import pathlib
from typing import Any

LOG_DIR = pathlib.Path(__file__).resolve().parents[1] / "logs"

_CONVERSATION_KINDS = {"incoming", "own"}


class AgentTrace:
    """Appends memory turns to an agent's conversation + memory JSONL logs."""

    def __init__(self, agent_name: str, log_dir: pathlib.Path | str | None = None):
        """Create the trace for one agent.

        Args:
            agent_name: The agent's role name; becomes part of the filenames.
            log_dir: Directory for the log files. Defaults to the repo's logs/.
        """
        directory = pathlib.Path(log_dir) if log_dir is not None else LOG_DIR
        directory.mkdir(parents=True, exist_ok=True)
        self.agent_name = agent_name
        self.conversation_path = directory / f"agent_{agent_name}.conversation.jsonl"
        self.memory_path = directory / f"agent_{agent_name}.memory.jsonl"

    def record(self, turn: dict, source: str) -> None:
        """Log one turn that entered memory.

        Every turn goes to the memory log; `incoming`/`own` turns additionally
        go to the conversation log.

        Args:
            turn: The neutral memory turn (see engine.Memory).
            source: How it entered memory — "run", "seed", or "inject".
        """
        # Mixed value types by design (str, bool flag, dict args/results), so
        # annotate explicitly — a bare literal would be inferred dict[str, str].
        entry: dict[str, Any] = {
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "agent": self.agent_name,
            "source": source,
        }
        for key, value in turn.items():
            if key == "provider_raw":
                entry["provider_raw"] = value is not None  # presence flag only
            else:
                entry[key] = value

        line = json.dumps(entry, ensure_ascii=False, default=str) + "\n"
        with open(self.memory_path, "a", encoding="utf-8") as f:
            f.write(line)
        if turn.get("kind") in _CONVERSATION_KINDS:
            with open(self.conversation_path, "a", encoding="utf-8") as f:
                f.write(line)
