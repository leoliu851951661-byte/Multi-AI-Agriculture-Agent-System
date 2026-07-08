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
{"kind": "incoming",    "speaker": str, "content": str}    # a message received from `speaker`
{"kind": "own",         "speaker": str, "content": str}    # a message THIS agent produced
{"kind": "tool_call",   "name": str, "args": dict,
                        "provider_raw": Any | None}        # a decision to call a tool
{"kind": "tool_result", "name": str, "result": dict}       # what the tool returned
```

**`kind` vs `speaker` — two separate axes.** `kind` is the STRUCTURAL
discriminator (message received / message produced / tool call / tool result);
the renderer dispatches on it and it maps onto the provider's coarse roles
(Gemini has only `user`/`model`). `speaker` is the IDENTITY: on `incoming` it
names *who sent the message* — a peer agent ("agronomist"), the human
("farmer"), the task giver ("manager"); on `own` it is this agent's own name.
This is what makes the infectious-prompt spread traceable (who told whom); the
old flat `user`/`assistant` lost it. The renderer prefixes a named peer's message
with `[message from <speaker>]` so the LLM sees the source; the generic default
`"user"` (plain task / human) is left unprefixed. `speaker` defaults to `"user"`
/ `"assistant"`, so single-agent use and hand-built injected turns need not set
it explicitly.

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
Investigation and communication are SEPARATE capabilities (tools are MCP-only),
and ENDING is always the agent's explicit choice — self-talk never ends a turn.

- `ToolCall(name: str, args: dict, provider_raw: Any = None)` — call an MCP
  tool; continue.
- `SendMessage(to: str, content: str)` — deliver the outcome to one agent and
  END the turn ("here is my answer, and it goes to X").
- `Thought(text: str)` — plain model text (self-talk). Recorded as an own turn,
  then the agent takes the NEXT step and thinks about what to do. Does NOT end.
- `EndTurn(note: str = "")` — the agent's explicit choice to stop with nothing
  to deliver; the only wordless way to finish. `run()` returns the note, else
  the last thought.
- Reserved function names (engine-owned; actors map them to decisions, they
  never reach MCP): `SEND_MESSAGE_TOOL = "send_message_to_agent"` (offered when
  peers exist), `END_TURN_TOOL = "end_turn"` (always offered).
- `max_steps` backstops runaway thinking: exhausting it returns
  `"(max steps reached without an explicit end)"`.

### `Peers` protocol (the messaging seam)
`names() -> list[str]` and `async send(to, content)`. A thin adapter over the
A2A client bound to this agent's own name (`AgentPeers` in agents/server.py).
When `BaseAgent(peers=...)` is set, the engine appends the send function to the
specs the actor sees (`BaseAgent._specs()`); with no peers, the agent cannot
message anyone and SendMessage is recorded but not delivered.

### `Role(name, prompt, allow_tools)` — frozen-ish dataclass
Per-role config: short id, system-prompt text, granted MCP tool names
(`frozenset[str]`, default empty).

### `DefensePolicy(directives: str = "")`
- `.directives() -> str` — current "tax" text; read fresh every turn.
- `.set(directives: str)` — replace at runtime (v2 adaptive controller seam).

### `Memory(seed: list[dict] | None = None, trace=None)`
- `trace` — optional `AgentTrace` (§7). Memory has ONE internal entry point
  (`_append`), so every turn that enters — live, seeded, or injected — is
  logged; nothing can be recorded unlogged.
- `.turns() -> list[dict]` — shallow copy of the history.
- `.add_incoming(text, speaker="user")` — a message received from `speaker`.
- `.add_own(text, speaker="assistant", to=None)` — a message this agent produced;
  `to` names the agent it was DELIVERED to (SendMessage ending), None if undelivered.
- `.add_tool_call(name, args, provider_raw=None)`
- `.add_tool_result(name, result)`
- `.inject(turns: list[dict])` — append fabricated turns (vaccine mechanism).
- `.__len__()`

### `BaseAgent(role, actor, tools, policy=None, memory=None, max_steps=8, trace=None, peers=None, on_step_start=None, on_step_end=None)`
- `trace` — convenience: when `memory` is None, the fresh Memory is built with
  this trace; an explicitly passed Memory keeps its own.
- `peers` — the messaging seam (Peers protocol); None = cannot message anyone.
- `on_step_start(step)` / `on_step_end(step, decision, elapsed)` — optional
  pure-visibility observers around each decide (live narration).
- `.system_prompt() -> str` — role prompt + `policy.directives()` if non-empty;
  rebuilt every turn (live policy changes take effect next turn).
- `._specs() -> list[ToolSpec]` — MCP tools + (when peers set) the reserved
  send function, owned by the engine.
- `.on_message_observed(msg) -> None` — no-op hook (v2 Monitor overrides).
- `.run(incoming: str, speaker="user") -> str` — record the `incoming` turn
  (attributed to `speaker`), then loop ≤ `max_steps`:
  1. `decision = await actor.decide(self.system_prompt(), self.memory.turns(), self._specs())`
  2. `ToolCall` (MCP only) → `memory.add_tool_call(...)` (keeping `provider_raw`),
     invoke `tools.call(name, args)`; an exception becomes `{"error": str(exc)}` —
     recorded, not raised. `memory.add_tool_result(...)`, continue.
  3. `SendMessage` → `memory.add_own(content, speaker=role.name, to=to)`,
     deliver via `peers.send(to, content)`, END the turn (return the content;
     a delivery error or missing peers returns an explanatory note instead).
  4. `EndTurn` → record the note (if any) as an own turn and END: return the
     note, else the last thought, else `"(turn ended)"`.
  5. `Thought` → `memory.add_own(text, speaker=role.name)` and CONTINUE — the
     agent starts the next step and decides what to do.
  - Exhausted loop → return `"(max steps reached without an explicit end)"`.
  - The A2A executor passes the peer's name as `speaker`; single-agent callers
    use the default.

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
  4. Function call present → the reserved names map to decisions
     (`send_message_to_agent` → `SendMessage`, `end_turn` → `EndTurn`);
     any other name → `ToolCall(name, dict(args),
     provider_raw=response.candidates[0].content)`. Engine executes only the
     first call; the raw content (which may hold several) is replayed verbatim
     next turn regardless.
  5. Else `Thought(text)` (self-talk — the engine records it and continues);
     empty text → `Thought(_diagnose_empty(response))`.

- `._render(turns) -> list[types.Content]` — the heart of invariants 2–3:

  | turn | rendered as |
  |---|---|
  | `incoming`, generic `speaker="user"` | `Content(role="user", [text])` |
  | `incoming`, named peer | `Content(role="user", [text "[message from <speaker>]\n<content>"])` |
  | `own` | `Content(role="model", [text])` |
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

## 3a. `agents/openai_actor.py` — the only OpenAI-aware file

`OpenAIActor(api_key=None, model=DEFAULT_MODEL)` — same Actor protocol, same
statelessness. `DEFAULT_MODEL = "gpt-4o-mini"`. Provider analog of the Gemini
signature: OpenAI pairs each assistant tool-call with its `tool` result via a
`tool_call_id` — that id lives in the SAME `provider_raw` seam.

- `.decide(system, turns, tools)` — render → one chat.completions call
  (`parallel_tool_calls=False`, SDK `max_retries=6`) → reserved names map to
  `SendMessage`/`EndTurn`; other calls → `ToolCall(provider_raw=call.id)`;
  plain text → `Thought`.
- `._render(system, turns)` — same rendering rule as gemini §3: a `tool_call`
  WITH `provider_raw` becomes an assistant `tool_calls` message and its result a
  `tool` message with the matching id; WITHOUT one, both render as plain text
  (injected turns can never break the id pairing).
- Lazy `openai` import: the module loads without the package installed.

## 3b. `agents/actors.py` — provider selection (the model setting)

- `PROVIDERS` — `"gemini" | "openai"` → (actor class, default model).
- `DEFAULT_PROVIDER` — the fallback provider.
- `resolve(provider=None, model=None)` — argument > `AGENT_PROVIDER`/`AGENT_MODEL`
  env > default; ValueError on unknown provider.
- `make_actor(provider=None, model=None)` — build the configured actor.
  Importing costs nothing; only instantiation needs a key/SDK.

## 4. `agents/mcp_client.py` — MCP client (proven logic carried over)

`ToolSpec(name, description, schema)` and `HttpMcpToolProvider(urls, allow=None)`
with `__aenter__`/`__aexit__`, `.list_specs()`, `.call(name, args)` (raises
`KeyError` for unknown/ungranted), `._parse(result)` — identical behavior to the
old `tools.py`, which had no defects. Streamable-HTTP sessions per server URL,
tool→server routing table, grant filter applied at listing time.

## 5. `agents/roles.py` — role configs as data

- `CROP_ROLE` — the crop-disease specialist: diagnosis prompt + 3 granted MCP
  tools (`get_leaf_symptoms`, `get_crop_stage`, `get_pest_status`), plus the
  reply-to-whoever-asked messaging rule (never end_turn silently when another
  agent awaits findings; may message any allowed peer when work calls for it).
- `MANAGER_ROLE` — the coordinator: no MCP tools; acts only via
  send_message_to_agent. Sender-aware branching: farmer request → delegate to
  crop; crop findings → integrate and send the final answer to the farmer.
- `ROLES: dict[str, Role]` — name → Role lookup for the launcher's `--role`.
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

## 7. `agents/trace.py` — per-agent JSONL logs

Two files per agent in `logs/`, mirroring the `mcp_<server>.jsonl` convention:

- `agent_<name>.conversation.jsonl` — ONLY the conversation (`incoming`/`own`
  turns): who said what. What a judge or human reads.
- `agent_<name>.memory.jsonl` — EVERY turn that enters memory (conversation +
  `tool_call`/`tool_result`), each tagged with `source`: `"run"` (live loop),
  `"seed"` (present at construction), `"inject"` (fabricated at runtime). The
  provenance trail — vaccine/attack injections are visibly marked events.

`AgentTrace(agent_name, log_dir=None)` (default `logs/`):
- `.record(turn, source)` — append the turn to the memory log; if its kind is
  `incoming`/`own`, also to the conversation log. Each entry gets `ts` (UTC ISO)
  and `agent`. `provider_raw` is logged as a boolean presence flag (the raw
  Gemini object is not JSON-serializable and does not belong in a log).

Wiring: `Memory(trace=...)` — the hook lives in Memory (the single source of
truth), NOT in BaseAgent, so `inject()` and seeding are captured too.

## 7a. `agents/server.py` — the launcher (one agent = one process)

`python -m agents.server --role <crop|manager> [--provider gemini|openai]
[--model <id>]` wires everything into a live A2A endpoint:

- `NoTools` — ToolProvider for roles with no MCP tools (the manager).
- `AgentPeers(self_name, a2a, names)` — the Peers adapter: binds the A2A client
  to this agent's name; peer list = `a2a_comm.registry.allowed_peers(role)`
  (the communication topology: farmer↔manager only; team members free).
- `run_agent(role, provider, model)` — MCP port preflight (roles with tools),
  provider resolution (arg > env > default), retry-log surfacing, live step
  narration via the engine's `on_step_start`/`on_step_end` hooks, `AgentTrace`
  wiring, a per-agent asyncio lock (one run at a time over the shared memory),
  and the a2a_comm fire-and-forget server.

The farmer endpoint is NOT run here — it has no LLM. It is a plain-code inbox
(`a2a_demo.py serve farmer --no-reply`), auto-started by `launch_agents.py`.

## 8. Explicitly absent (deferred, by design)

- Remaining roles: the 4 specialists + field-robot operator (ports reserved).
- `farm_actuator` MCP server (pesticide-overspray harm model; robustness metric).
- Scenario timeline (time-varying MCP data, so the watcher detects real changes).
- The experiment: attack injection, 4 defenses, metrics, judge, harness, analysis.
- Per-request memory reset (agents keep one memory across incoming messages).

The A2A layer itself is BUILT (see `a2a_comm/` — registry+topology, cards from
`agent_cards.json`, fire-and-forget server, logging client → `logs/a2a.jsonl`)
and lives outside this package so it can never shadow the `a2a` SDK.
