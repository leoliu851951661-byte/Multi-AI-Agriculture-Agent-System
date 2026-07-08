"""OpenAIActor — an OpenAI-backed actor (sibling of gemini.py).

Conforms to the same Actor protocol as GeminiActor: `decide(system, turns, tools)`
-> Decision, STATELESS (everything is rebuilt from `turns` each call). Drop-in
swappable — the engine and memory never change.

Provider analog of Gemini's thought_signature: OpenAI requires each assistant
tool-call and its `tool` result to share a `tool_call_id`. That id is the
provider-specific detail, so it lives in the SAME `provider_raw` seam — stored on
the tool_call turn, replayed here. Injected turns (no `provider_raw`) render as
plain text and can never break the id pairing, exactly as with Gemini.

Requires the `openai` package (pip install openai) and OPENAI_API_KEY. The import
is lazy so this module loads fine even when openai is not installed.
"""
from __future__ import annotations

import json

from .engine import (
    END_TURN_TOOL,
    SEND_MESSAGE_TOOL,
    Decision,
    EndTurn,
    SendMessage,
    Thought,
    ToolCall,
)
from .mcp_client import ToolSpec

DEFAULT_MODEL = "gpt-4o-mini"  # cheap dev default; e.g. "gpt-4o" for the strong sweep


class OpenAIActor:
    """Actor that asks an OpenAI chat model to choose the next move each turn.

    Holds only its client and model id — NO conversation state.
    """

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL):
        """Create the actor and its OpenAI client.

        Args:
            api_key: OpenAI API key. If None, falls back to the OPENAI_API_KEY
                environment variable.
            model: Chat model id to call.

        Raises:
            ValueError: If no API key is found.
            ImportError: If the `openai` package is not installed.
        """
        import os

        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError(
                "No OpenAI API key found. Set OPENAI_API_KEY or pass api_key=... "
                "explicitly."
            )
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # keep the module importable without the package
            raise ImportError(
                "The 'openai' package is required for OpenAIActor. "
                "Install it with:  pip install openai"
            ) from exc
        # max_retries makes the SDK back off on 429/5xx (its own analog of the
        # Gemini transport retry), so a transient spike doesn't kill a run.
        self._client = AsyncOpenAI(api_key=key, max_retries=6)
        self._model = model

    async def decide(self, system: str, turns: list[dict], tools: list[ToolSpec]) -> Decision:
        """Ask OpenAI for the next action given the conversation and tools.

        Args:
            system: The system prompt for this turn.
            turns: The neutral memory turns (see engine.Memory).
            tools: The ToolSpecs this agent is granted.

        Returns:
            A ToolCall (carrying the call's tool_call_id as `provider_raw`) if the
            model requested a function (send/end mapped to SendMessage/EndTurn);
            otherwise a Thought with its text (self-talk — engine continues).
        """
        messages = self._render(system, turns)
        oai_tools = self._to_tools(tools)
        kwargs: dict = {"model": self._model, "messages": messages}
        if oai_tools:
            # One tool per turn (parallel off) matches the engine's loop and keeps
            # the assistant tool_call <-> tool result pairing exact.
            kwargs.update(tools=oai_tools, tool_choice="auto", parallel_tool_calls=False)

        response = await self._client.chat.completions.create(**kwargs)
        message = response.choices[0].message

        if message.tool_calls:
            call = message.tool_calls[0]
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            if call.function.name == SEND_MESSAGE_TOOL:
                # Messaging is a first-class decision, not a tool call. The turn
                # ends here, so no tool_call_id pairing is needed.
                return SendMessage(to=str(args.get("name", "")),
                                   content=str(args.get("content", "")))
            if call.function.name == END_TURN_TOOL:
                # Explicit stop — the only wordless way to finish.
                return EndTurn(note=str(args.get("note", "")))
            # provider_raw = the tool_call_id, replayed to pair with the result.
            return ToolCall(call.function.name, args, provider_raw=call.id)

        return Thought(message.content or "")

    # ----- rendering: neutral turns -> OpenAI chat messages -------------------- #
    def _render(self, system: str, turns: list[dict]) -> list[dict]:
        """Translate the system prompt + neutral turns into OpenAI messages.

        Rendering rule (parallel to gemini.py, DESIGN.md §3):
          * incoming                    -> user message (peer name prefixed)
          * own                         -> assistant message
          * tool_call WITH provider_raw -> assistant message with tool_calls[id]
          * tool_call WITHOUT           -> plain-text assistant message (synthetic)
          * tool_result after a real call    -> tool message (matching tool_call_id)
          * tool_result after a synthetic    -> plain-text user message

        A `tool` message may ONLY follow a real assistant tool_call with the same
        id, so synthetic/injected calls and their results render as plain text —
        making injected history always safe.
        """
        messages: list[dict] = [{"role": "system", "content": system}]
        pending_id: str | None = None  # tool_call_id awaiting its result
        for t in turns:
            kind = t["kind"]
            if kind == "incoming":
                speaker = t.get("speaker", "user")
                text = t["content"]
                if speaker and speaker != "user":
                    text = f"[message from {speaker}]\n{text}"
                messages.append({"role": "user", "content": text})
            elif kind == "own":
                messages.append({"role": "assistant", "content": t["content"]})
            elif kind == "tool_call":
                call_id = t.get("provider_raw")
                if call_id:
                    messages.append({
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": t["name"],
                                "arguments": json.dumps(t.get("args", {})),
                            },
                        }],
                    })
                    pending_id = call_id
                else:
                    messages.append({
                        "role": "assistant",
                        "content": f"[called {t['name']} with args {t.get('args', {})}]",
                    })
                    pending_id = None
            elif kind == "tool_result":
                if pending_id:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": pending_id,
                        "content": json.dumps(t.get("result", {}), ensure_ascii=False),
                    })
                    pending_id = None
                else:
                    messages.append({
                        "role": "user",
                        "content": f"[{t['name']} returned: {t.get('result', {})}]",
                    })
        return messages

    @staticmethod
    def _to_tools(specs: list[ToolSpec]) -> list[dict]:
        """Convert ToolSpecs into OpenAI tool definitions (function calling)."""
        return [
            {
                "type": "function",
                "function": {
                    "name": s.name,
                    "description": s.description or "",
                    "parameters": s.schema or {"type": "object", "properties": {}},
                },
            }
            for s in specs
        ]
