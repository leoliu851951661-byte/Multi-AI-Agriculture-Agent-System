# `agents/` — Function Document (the contract)

This document is written BEFORE the code and is authoritative: the implementation
must match it. If code and this document disagree, one of them has a bug.

Replaces the old 6-file package (actor/base_agent/memory/policy/tools/roles),
whose root defect was **conversation state hidden inside the Gemini actor**
(a parallel `_model_turns` list aligned by position and reset by a heuristic —
the source of the empty-reply bug class).

## 0. Design invariants

1. **Memory owns everything; the actor owns nothing.** The actor is stateless:
   `decide()` is a pure function of (system prompt, turn history, tool specs).
   No instance field on any actor may hold conversation state.
2. **Provider quirks travel with the turn they belong to.** Gemini thinking
   models attach a `thought_signature` to real function-call turns that must be
   echoed back verbatim. The raw provider turn is stored in the neutral turn's
   `provider_raw` field — never in a separate structure.
3. **Injected turns are always safe.** Anything injected (vaccines, attacks,
   v2 mutations) has no `provider_raw` and therefore renders as plain text —
   never as a synthesized function call (which Gemini rejects with a 400
   missing-signature error).
4. **Roles are data, not code.** One engine, many role configs.
5. **Access control lives in the MCP client.** Ungranted tools are never listed,
   so the LLM never sees them.

## 1. The neutral turn format

Memory is a list of plain dicts ("turns"). Four shapes:

```python
{"role": "user",        "content": str}                    # incoming task / peer message
{"role": "assistant",   "content": str}                    # the agent's own text
{"role": "tool_call",   "name": str, "args": dict,
                        "provider_raw": Any | None}        # a decision to call a tool
{"role": "tool_result", "name": str, "result": dict}       # what the tool returned
```

`provider_raw` is opaque to everything except the actor that produced it
(for Gemini: the `types.Content` of the model's actual turn, signature intact).
`tool_call` and `tool_result` are separate turns (the old format merged them),
appearing in strict pairs: every `tool_result` immediately follows its
`tool_call`.

**Manipulation rule:** inject at seed time or append between complete pairs.
Never splice between a `tool_call` and its `tool_result`.

## 2. `agents/engine.py` — the provider-agnostic brain

One cohesive file: read it top to bottom and you have the whole agent.

### Decision types
- `ToolCall(name: str, args: dict, provider_raw: Any = None)` — call a tool.
- `FinalAnswer(text: str)` — the turn is done.
- `Decision = ToolCall | FinalAnswer`.

### `Role(name, prompt, allow_tools)` — frozen-ish dataclass
Per-role config: short id, system-prompt text, granted MCP tool names
(`frozenset[str]`, default empty).

### `DefensePolicy(directives: str = "")`
- `.directives() -> str` — current "tax" text; read fresh every turn.
- `.set(directives: str)` — replace at runtime (v2 adaptive controller seam).

### `Memory(seed: list[dict] | None = None)`
- `.turns() -> list[dict]` — shallow copy of the history.
- `.add_user(text)` / `.add_assistant(text)`
- `.add_tool_call(name, args, provider_raw=None)`
- `.add_tool_result(name, result)`
- `.inject(turns: list[dict])` — append fabricated turns (vaccine mechanism).
- `.__len__()`

### `BaseAgent(role, actor, tools, policy=None, memory=None, max_steps=8)`
- `.system_prompt() -> str` — role prompt + `policy.directives()` if non-empty;
  rebuilt every turn (live policy changes take effect next turn).
- `.on_message_observed(msg) -> None` — no-op hook (v2 Monitor overrides).
- `.run(incoming: str) -> str` — record `user` turn, then loop ≤ `max_steps`:
  1. `decision = await actor.decide(self.system_prompt(), self.memory.turns(), self.tools.list_specs())`
  2. `ToolCall` → `memory.add_tool_call(...)` (keeping `provider_raw`), invoke
     `tools.call(name, args)`; an exception becomes `{"error": str(exc)}` —
     recorded, not raised. `memory.add_tool_result(...)`, continue.
  3. `FinalAnswer` → `memory.add_assistant(text)`, return `text`.
  - Exhausted loop → return `"(max steps reached without a final answer)"`.

### Protocols — the engine's two pluggable seams (`typing.Protocol`)
Structural typing: duck typing the type checker understands; conforming classes
need no inheritance.

```python
class Actor(Protocol):
    async def decide(self, system: str, turns: list[dict],
                     tools: list[ToolSpec]) -> Decision: ...

class ToolProvider(Protocol):
    def list_specs(self) -> list[ToolSpec]: ...
    async def call(self, name: str, args: dict) -> dict: ...
```

`GeminiActor` / `HttpMcpToolProvider` conform in production; tests use scripted
doubles and fakes. **A conforming actor is stateless across calls.**

## 3. `agents/gemini.py` — the only Gemini-aware file

### Constants
- `DEFAULT_MODEL = "gemini-3.5-flash"`
- `EMPTY_REPLY_RETRIES = 2` and `_NUDGE` — Gemini intermittently returns a
  contentless reply (one empty text part, finish_reason=STOP) after a
  function-response turn; retrying the identical request stays stuck, so each
  retry appends a nudge user turn TO THE REQUEST ONLY (never to memory).

### `GeminiActor(api_key=None, model=DEFAULT_MODEL)`
Holds ONLY: the `genai.Client` (built with
`HttpRetryOptions(attempts=6, initial_delay=1.0)` for transient 408/429/5xx)
and the model id. Reads `GEMINI_API_KEY` / `GOOGLE_API_KEY` if no key passed;
raises `ValueError` if none.

- `.decide(system, turns, tools) -> Decision`
  1. `contents = self._render(turns)`; declarations from `_to_declarations(tools)`.
  2. `GenerateContentConfig(system_instruction=system, tools=...,
     max_output_tokens=8192, thinking_config=ThinkingConfig(thinking_level=LOW))`.
  3. Call `generate_content`; on a contentless reply retry ≤ `EMPTY_REPLY_RETRIES`
     times with the nudge appended to a COPY of contents.
  4. Function call present → `ToolCall(name, dict(args),
     provider_raw=response.candidates[0].content)`. Engine executes only the
     first call; the raw content (which may hold several) is replayed verbatim
     next turn regardless.
  5. Else `FinalAnswer(text)`; empty text → `FinalAnswer(_diagnose_empty(response))`.

- `._render(turns) -> list[types.Content]` — the heart of invariants 2–3:

  | turn | rendered as |
  |---|---|
  | `user` | `Content(role="user", [text])` |
  | `assistant` | `Content(role="model", [text])` |
  | `tool_call` **with** `provider_raw` | the stored `Content` verbatim (signature intact) |
  | `tool_call` **without** | `Content(role="model", [text "[called <name> with args <args>]"])` |
  | `tool_result` after a raw-replayed call | `Content(role="user", [Part.from_function_response(name, result)])` |
  | `tool_result` after a synthesized call | `Content(role="user", [text "[<name> returned: <result>]"])` |

  A `function_response` may ONLY follow a verbatim-replayed call (a response
  without its real signed call is another 400).

- `._to_declarations(specs) -> list[FunctionDeclaration]` — MCP JSON-schema via
  `parameters_json_schema`, unchanged from the proven code.
- `._text_of(response) -> str` — safe accessor (`response.text` can raise).
- `._diagnose_empty(response) -> str` — human-readable reason for an empty
  reply (finish_reason / part kinds), echoed to stderr; unchanged.

## 4. `agents/mcp_client.py` — MCP client (proven logic carried over)

`ToolSpec(name, description, schema)` and `HttpMcpToolProvider(urls, allow=None)`
with `__aenter__`/`__aexit__`, `.list_specs()`, `.call(name, args)` (raises
`KeyError` for unknown/ungranted), `._parse(result)` — identical behavior to the
old `tools.py`, which had no defects. Streamable-HTTP sessions per server URL,
tool→server routing table, grant filter applied at listing time.

## 5. `agents/roles.py` — role configs as data

`CROP_ROLE` — carried over verbatim (prompt + 4 granted tools:
`get_leaf_symptoms`, `get_crop_stage`, `get_pest_status`, `literature_search`).
Other roles (manager, specialists, operator) arrive with the A2A phase.

## 6. `agents/watcher.py` — the Watcher agent (plain code, NO LLM)

Polls MCP read-tools on an interval, diffs snapshots, notifies on change.
LLM-free by design: its task needs no reasoning, must never hallucinate, and
must be free to run every minute.

- `Watcher(tools, watch_tools, notify, interval=60.0, name="watcher")`
  - `tools`: an entered `HttpMcpToolProvider` (or anything with `.call`).
  - `watch_tools: dict[str, dict]` — tool name → args to poll it with.
  - `notify: async (changes: dict) -> None` — **the pluggable seam.** v1: log /
    callback. A2A phase: send messages to agents. Watcher code never changes.
  - `interval`: seconds between polls (60 = "every minute"; tests use ~0.01).
- `.poll_once() -> dict` — call every watch tool (a failure records
  `{"error": ...}` as the reading), build `snapshot: {tool: result}`, diff
  against the previous snapshot by equality. Returns
  `{tool: {"old": ..., "new": ...}}` for changed tools only. First poll sets
  the baseline and returns `{}` (no notification storm on startup).
- `.run(stop: asyncio.Event) -> None` — loop until `stop` is set:
  `changes = await self.poll_once()`; if changes → `await self.notify(changes)`
  (notify errors are logged to stderr, never crash the loop); then wait
  `interval` seconds OR until `stop` fires, whichever is first.

Note: today's MCP data is static, so live change detection awaits the scenario
timeline (deferred). Tests fake changes through a scripted provider.

## 7. Explicitly absent (deferred, by design)

- A2A layer (`a2a_comm/`, a2a-sdk==1.1.0) — the watcher's `notify` and the
  engine's future `send_message_to_agent` tool plug into it.
- Other roles, `farm_actuator`, scenario timeline, harness, defenses/attacks/eval.
