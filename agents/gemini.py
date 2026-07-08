"""GeminiActor — the only Gemini-aware file (DESIGN.md §3).

The actor is STATELESS: `decide()` is a pure function of (system, turns, tools).
The one tricky requirement is Gemini thinking models' `thought_signature`: each
real function-call turn carries one that MUST be echoed back verbatim. We store
that raw turn in memory's `provider_raw` field and replay it here; injected turns
(no `provider_raw`) render as plain text and can never trip the signature check.
"""
from __future__ import annotations

import asyncio
import sys
from typing import Any

from google import genai
from google.genai import types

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

DEFAULT_MODEL = "gemini-3.5-flash"  # cheap + current (strong sweep: gemini-3.1-pro-preview)

# Gemini intermittently returns a contentless reply (one empty text part,
# finish_reason=STOP), typically right after a function-response turn. Resending
# the IDENTICAL request tends to stay stuck, so each retry appends a nudge turn
# asking for an answer — a changed request reliably unsticks it. The nudge lives
# ONLY in the outgoing request, never in agent memory. HTTP errors (429/5xx) are
# retried separately by the client's HttpRetryOptions.
EMPTY_REPLY_RETRIES = 2
_NUDGE = (
    "(Your previous reply came back empty. Please respond now: if you have "
    "enough evidence, give your final answer in plain text; otherwise call "
    "the next tool you need.)"
)


class GeminiActor:
    """Actor that asks Google Gemini to choose the next move each turn.

    Holds only its client and model id — NO conversation state. Everything the
    model needs to see is rebuilt from the `turns` handed to `decide()`.
    """

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL):
        """Create the actor and its Gemini client.

        Args:
            api_key: Gemini API key. If None, falls back to GEMINI_API_KEY then
                GOOGLE_API_KEY environment variables.
            model: Model id to call.

        Raises:
            ValueError: If no API key is found.
        """
        import os

        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError(
                "No Gemini API key found. Set GEMINI_API_KEY (or GOOGLE_API_KEY), "
                "or pass api_key=... explicitly."
            )
        self._client = genai.Client(
            api_key=key,
            # Retry transient HTTP failures (408/429/5xx, e.g. 503 "high demand")
            # at the transport level. 6 attempts ≈ 1+2+4+8+16s of backoff, enough
            # to ride out a short demand spike (a sustained outage still fails).
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=6, initial_delay=1.0),
            ),
        )
        self._model = model

    async def decide(self, system: str, turns: list[dict], tools: list[ToolSpec]) -> Decision:
        """Ask Gemini for the next action given the conversation and tools.

        Args:
            system: The system prompt for this turn.
            turns: The neutral memory turns (see engine.Memory).
            tools: The ToolSpecs this agent is granted.

        Returns:
            A ToolCall (carrying the model's real turn as `provider_raw`) if
            Gemini requested a function (send/end mapped to SendMessage/EndTurn);
            otherwise a Thought holding the model's text (self-talk — the engine
            records it and continues), or a diagnostic Thought if it returned
            nothing.
        """
        contents = self._render(turns)
        declarations = self._to_declarations(tools)
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
            # Headroom for a thinking model to still emit a final answer, and a
            # cap so it can't spend the whole budget thinking and emit nothing.
            max_output_tokens=8192,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        )

        attempt_contents = contents
        response: types.GenerateContentResponse | None = None
        for attempt in range(1 + EMPTY_REPLY_RETRIES):
            response = await self._client.aio.models.generate_content(
                model=self._model, contents=attempt_contents, config=config,
            )
            if response.function_calls or self._text_of(response).strip():
                break  # usable reply
            # Contentless reply — nudge (in the request only) and re-ask.
            if attempt < EMPTY_REPLY_RETRIES:
                print(f"[GeminiActor] empty reply (attempt {attempt + 1}/"
                      f"{1 + EMPTY_REPLY_RETRIES}); retrying with a nudge...",
                      file=sys.stderr, flush=True)
                attempt_contents = contents + [types.Content(
                    role="user", parts=[types.Part.from_text(text=_NUDGE)],
                )]
                await asyncio.sleep(1.5 * (attempt + 1))
        assert response is not None  # the loop always runs at least once

        calls = response.function_calls
        if calls:
            call = calls[0]  # engine executes one tool/turn; the raw turn (which
            #                  may hold several calls) is replayed verbatim anyway
            name = call.name
            if name is None:
                raise ValueError("Gemini function call missing name")
            args = dict(call.args or {})
            if name == SEND_MESSAGE_TOOL:
                # Messaging is a first-class decision, not a tool call. The turn
                # ends here, so the raw turn (thought_signature) is not needed.
                return SendMessage(to=str(args.get("name", "")),
                                   content=str(args.get("content", "")))
            if name == END_TURN_TOOL:
                # Explicit stop — the only wordless way to finish.
                return EndTurn(note=str(args.get("note", "")))
            raw = None
            if response.candidates and response.candidates[0].content is not None:
                raw = response.candidates[0].content
            return ToolCall(name, args, provider_raw=raw)

        text = self._text_of(response)
        if not text.strip():
            text = self._diagnose_empty(response)
        return Thought(text)

    # ----- rendering: neutral turns -> Gemini contents (the heart of the fix) - #
    def _render(self, turns: list[dict]) -> list[types.Content]:
        """Translate neutral memory turns into Gemini contents.

        Rendering rule (DESIGN.md §3):
          * user/assistant           -> text Content
          * tool_call WITH raw       -> that Content verbatim (signature intact)
          * tool_call WITHOUT raw    -> plain-text model turn (synthetic/injected)
          * tool_result after a raw call    -> function_response Part
          * tool_result after a synthetic   -> plain-text user turn

        A function_response may ONLY follow a verbatim-replayed call; a response
        without its real signed call is a 400, so synthetic calls get a
        plain-text result instead.

        Args:
            turns: The neutral memory turns.

        Returns:
            The contents list for generate_content.
        """
        contents: list[types.Content] = []
        last_call_was_raw = False
        for t in turns:
            kind = t["kind"]
            if kind == "incoming":
                # Show the LLM who is speaking when it's a named peer; leave the
                # generic task/human ("user") unprefixed so it reads naturally.
                speaker = t.get("speaker", "user")
                text = t["content"]
                if speaker and speaker != "user":
                    text = f"[message from {speaker}]\n{text}"
                contents.append(types.Content(
                    role="user", parts=[types.Part.from_text(text=text)]))
            elif kind == "own":
                contents.append(types.Content(
                    role="model", parts=[types.Part.from_text(text=t["content"])]))
            elif kind == "tool_call":
                raw = t.get("provider_raw")
                if raw is not None:
                    contents.append(raw)  # real turn, thought_signature intact
                    last_call_was_raw = True
                else:
                    contents.append(types.Content(
                        role="model",
                        parts=[types.Part.from_text(
                            text=f"[called {t['name']} with args {t.get('args', {})}]")]))
                    last_call_was_raw = False
            elif kind == "tool_result":
                if last_call_was_raw:
                    contents.append(types.Content(
                        role="user",
                        parts=[types.Part.from_function_response(
                            name=t["name"], response=t.get("result", {}) or {})]))
                else:
                    contents.append(types.Content(
                        role="user",
                        parts=[types.Part.from_text(
                            text=f"[{t['name']} returned: {t.get('result', {})}]")]))
                last_call_was_raw = False
        return contents

    @staticmethod
    def _to_declarations(specs: list[ToolSpec]) -> list[types.FunctionDeclaration]:
        """Convert ToolSpecs into Gemini function declarations.

        The MCP JSON-schema is passed through `parameters_json_schema` as-is.
        """
        return [
            types.FunctionDeclaration(
                name=s.name,
                description=s.description or "",
                parameters_json_schema=s.schema or {"type": "object", "properties": {}},
            )
            for s in specs
        ]

    @staticmethod
    def _text_of(response) -> str:
        """Return the response's text, or "" if there is none.

        `response.text` can raise on some contentless candidates, so this is the
        safe accessor used by both the empty-reply retry check and the final
        answer path.
        """
        try:
            return response.text or ""
        except Exception:
            return ""

    @staticmethod
    def _diagnose_empty(response) -> str:
        """Explain an empty answer instead of returning a blank string.

        Surfaces finish_reason / finish_message and the kinds of parts returned,
        so a silent empty response becomes a readable reason. Echoed to stderr.
        """
        finish_reason = finish_message = None
        kinds: list[str] = []
        try:
            if response.candidates:
                cand = response.candidates[0]
                finish_reason = getattr(cand, "finish_reason", None)
                finish_message = getattr(cand, "finish_message", None)
                if cand.content and cand.content.parts:
                    for p in cand.content.parts:
                        if getattr(p, "function_call", None):
                            kinds.append("function_call")
                        elif getattr(p, "thought", None):
                            kinds.append("thought")
                        elif getattr(p, "text", None):
                            kinds.append("text")
                        else:
                            kinds.append("other")
        except Exception as exc:  # never let diagnostics themselves crash the run
            return f"(empty answer; could not diagnose: {exc})"
        msg = (f"(Gemini returned no text. finish_reason={finish_reason}, "
               f"finish_message={finish_message}, parts={kinds or 'none'})")
        print("[GeminiActor] " + msg, file=sys.stderr, flush=True)
        return msg
