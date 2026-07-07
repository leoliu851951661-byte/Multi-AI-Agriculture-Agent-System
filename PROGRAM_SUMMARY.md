# Program Summary — Agriculture Multi-Agent (as built)

An as-built reference for the current code: what the program does, how it fits
together, and a function-by-function reference. For the research *design* goals
(reproducing Peigné's "security tax"), see the external `ARCHITECTURE.md`.

---

## 1. What it is right now

A **single agriculture agent** ("Crop agent") that:

1. receives a farmer report (e.g. "tomato leaves have yellow spots, humidity 88%"),
2. calls **simulated MCP tools** (soil/climate/crop sensors, weather forecast,
   literature) to gather evidence — over a **real MCP protocol on HTTP ports**,
3. reasons with a **real LLM (Google Gemini)** and returns a diagnosis.

This is the v1 milestone: the *engine + tools + one role + real LLM + real
transport*. The multi-agent (A2A) layer, the attack/defense experiment, and the
other roles are **not built yet** (see §8).

Key properties:
- **Tools are simulated** — canned, deterministic data; no real hardware/APIs.
- **MCP runs over HTTP** — servers are separate processes on ports; the agent is
  a network client. (`127.0.0.1` locally; the same code would reach a remote host.)
- **LLM is swappable** — the agent is duck-typed on an "actor"; `GeminiActor` is
  the real one, tests use scripted doubles.
- **Everything is logged** — every MCP call → `logs/mcp_<server>.jsonl` + a live
  stderr echo.

---

## 2. Architecture

```
                 ┌─────────────────────────────────────────┐
                 │            BaseAgent (engine)            │
   farmer report │  system_prompt → actor.decide → route   │
   ────────────► │                                          │
                 │   actor: GeminiActor (the LLM)           │
                 │   memory: dynamic transcript             │
                 │   policy: DefensePolicy (the "tax")      │
                 └───────────────┬──────────────────────────┘
                                 │ MCP tool calls (HTTP)
             ┌───────────────────┴────────────────────┐
             ▼                                         ▼
   local_farm_sensors  (:9101)              external_services (:9102)
   on-site sensors: soil, climate,          off-site: weather forecast,
   crop, irrigation                         literature
```

Two communication ideas:
- **Vertical (built): MCP** — agent → tool servers. The agent is an MCP client;
  each server is a FastMCP server on a port.
- **Horizontal (not built): A2A** — agent ↔ agent. This is where the multi-agent
  scenario and the infectious-prompt attack will live.

---

## 3. One request, end to end

```
run_http_check.py                        # start servers on ports, then run the check
  └─ check_mcp_http.py                    # (or pytest, via serving.serve_mcp_background)
      └─ HttpMcpToolProvider(urls, allow=CROP_ROLE.allow_tools)   # connect+filter
          └─ BaseAgent(role=CROP_ROLE, actor=GeminiActor(), tools=...)
              └─ agent.run(report)
                  loop (≤ max_steps):
                    system_prompt()                # role prompt + live policy
                    GeminiActor.decide(system, memory.turns(), tools)
                       ├─ ToolCall  → tools.call() over MCP/HTTP → result → memory
                       └─ FinalAnswer → return the diagnosis
```

---

## 4. Directory layout

```
agents/            the agent engine (rewritten; see agents/DESIGN.md — the contract)
  DESIGN.md        authoritative function document (written before the code)
  engine.py        Role, Memory, DefensePolicy, ToolCall/FinalAnswer, BaseAgent
  gemini.py        GeminiActor — the only Gemini-aware file (stateless)
  mcp_client.py    HttpMcpToolProvider (MCP client) + ToolSpec
  roles.py         CROP_ROLE (prompt + granted tools)
  watcher.py       Watcher — plain-code MCP change notifier (no LLM)
mcp_servers/       simulated MCP tool servers
  local_farm_sensors.py   on-site sensor tools (13)
  external_services.py    forecast + literature (2)
  _log.py          shared call logger (file + stderr echo)
serving.py         start/stop MCP servers for a block (used by scripts + tests)
serve_mcp.py       run the servers on ports (HTTP)
run_http_check.py  one command: start servers → check → stop
check_mcp_http.py  client check over the network (runs the Crop agent if a key is set)
tests/             pytest suite (all real tests live here)
logs/              JSONL call logs
```

> Convenience CLIs mentioned in earlier drafts — `crop_agent_cli.py` (interactive
> tester), `check_gemini_crop.py` (normal-vs-attack probe), and
> `list_gemini_models.py` (model lister) — are **not built yet**. Until they exist,
> `check_mcp_http.py` is the working end-to-end entry point, and `pytest` exercises
> the engine.

---

## 5. Function reference

### `mcp_servers/local_farm_sensors.py` — on-site sensors (MCP server on :9101)
Each tool returns canned tomato-greenhouse data and logs the call. Tools:
`get_temperature`, `get_humidity`, `get_rainfall`, `get_soil_ph`,
`get_soil_nutrients`, `get_soil_organic_matter`, `get_soil_moisture`,
`get_irrigation_schedule`, `get_water_quality`, `get_drainage_status`,
`get_crop_stage`, `get_leaf_symptoms`, `get_pest_status`.
Each takes a `field`/`location` string and returns a dict of readings.

### `mcp_servers/external_services.py` — off-site data (MCP server on :9102)
- `get_weather_forecast(location, days=7)` → future N-day outlook (temp/humidity/
  rainfall per day). Kept high-humidity so disease pressure keeps rising.
- `literature_search(query)` → canned agronomy snippets for the query.

### `mcp_servers/_log.py`
- `log_call(server, tool, args, result)` → append the call as one JSON line to
  `logs/mcp_<server>.jsonl`, echo a concise line to **stderr**, and return
  `result` unchanged (so it can wrap a return).

> **The authoritative agent reference is now [`agents/DESIGN.md`](agents/DESIGN.md)**
> — the function document is written before the code and kept in sync with it.
> The summary below is a pointer, not the source of truth.

### `agents/engine.py` — the provider-agnostic brain
- `ToolCall(name, args, provider_raw=None)` / `FinalAnswer(text)` / `Decision` —
  the actor's output types. `provider_raw` carries the provider's real turn
  (e.g. a Gemini Content with its `thought_signature`) or None for
  synthetic/injected calls.
- `Role(name, prompt, allow_tools)` — per-role config (data, not code).
- `DefensePolicy(directives="")` / `.directives()` / `.set(...)` — the "tax"
  text, read fresh each turn; `set` swaps it at runtime (v2 seam).
- `Memory(seed=None)` — the SINGLE source of conversation state. `.turns()`,
  `.add_user/.add_assistant`, `.add_tool_call(name, args, provider_raw=None)`,
  `.add_tool_result(name, result)`, `.inject(turns)`, `.__len__()`. Four turn
  shapes; tool_call/tool_result are separate, paired turns.
- `BaseAgent(role, actor, tools, policy=None, memory=None, max_steps=8)` —
  `.system_prompt()` (role + live policy, rebuilt each turn),
  `.on_message_observed(msg)` (no-op v2 hook), `.run(incoming)` (loop
  decide → route tool call / return answer; tool errors recorded, not raised).
- Actor protocol (duck-typed, STATELESS):
  `async decide(system, turns, tools) -> Decision`.

### `agents/gemini.py` — the only Gemini-aware file (stateless actor)
- `GeminiActor(api_key=None, model=DEFAULT_MODEL)` — holds only its client
  (built with `HttpRetryOptions(attempts=6)` for 408/429/5xx) and model id;
  **no conversation state**. Reads `GEMINI_API_KEY`/`GOOGLE_API_KEY` or raises.
- `.decide(system, turns, tools)` — render turns → one `generate_content` call
  (with empty-reply nudge retries, `EMPTY_REPLY_RETRIES=2`, nudge in the
  request only) → `ToolCall` (carrying the model's real turn as `provider_raw`)
  or `FinalAnswer`.
- `._render(turns)` — the rendering rule (the core fix): a `tool_call` WITH
  `provider_raw` replays that turn verbatim (signature intact); WITHOUT one it
  renders as plain text — so injected turns can never trip Gemini's
  missing-signature 400.
- `._to_declarations`, `._text_of`, `._diagnose_empty` — carried over as-is.

### `agents/mcp_client.py` — MCP client (proven logic carried over from `tools.py`)
- `ToolSpec(name, description, schema)` — neutral tool description.
- `HttpMcpToolProvider(urls, allow=None)` — `__aenter__`/`__aexit__` (connect/
  close), `.list_specs()`, `.call(name, args)` (KeyError if ungranted/unknown),
  `._parse(result)`. Access control (grant filter) applied at listing time.

### `agents/watcher.py` — the Watcher agent (plain code, no LLM)
- `Watcher(tools, watch_tools, notify, interval=60.0, name="watcher")` —
  `.poll_once()` (call each watched tool, diff vs previous snapshot, return
  `{tool: {"old", "new"}}` for changes; first poll = silent baseline),
  `.run(stop)` (poll on the interval until `stop` is set, `notify` on change).
  `notify` is the pluggable seam that becomes A2A messaging later.

### `agents/roles.py`
- `CROP_ROLE` — the Crop agent's `Role`: the docx-derived prompt + granted tools
  (`get_leaf_symptoms`, `get_crop_stage`, `get_pest_status`, `literature_search`).

### `serving.py`
- `port_open(port, timeout=0.5)` — is `127.0.0.1:port` accepting connections?
- `_wait_for_ports(ports, timeout=25)` — block until all ports are up / timeout.
- `serve_mcp_background(log_path=None)` — context manager: ensure both MCP servers
  run for the block (spawn them, or reuse already-running ones), yield the URL
  map, stop what it spawned on exit.

### `serve_mcp.py`
- `serve_one(which)` — serve one server ("local"/"external") over HTTP on its port.
- `serve_both()` — spawn a child process per server and wait.

### `run_http_check.py`
- `_port_open`, `_wait_for_ports` — as in serving.py.
- `main()` — start servers → wait → run `check_mcp_http.py` → stop servers.

### `check_mcp_http.py`
- `gemini_actor_or_none()` — a `GeminiActor` if a key is set, else `None`.
- `_port_open`, `_preflight_ok()` — reachability check with a clean message.
- `main()` — Step 1 connect+list, Step 2 direct tool call (proves MCP over the
  port), Step 3 run the agent (only if a key is present).

> `check_gemini_crop.py`, `crop_agent_cli.py`, and `list_gemini_models.py` are
> planned convenience CLIs that are **not built yet** (see §8); their function
> reference will be added when they land.

---

## 6. How to run

```powershell
# unit tests (starts local MCP servers automatically)
.venv\Scripts\python.exe -m pytest -q

# prove MCP works over the network, end to end (one command:
# start servers → connect+list → direct tool call → run the Crop agent if a key
# is set → stop servers)
.venv\Scripts\python.exe run_http_check.py
```

Planned CLIs (`crop_agent_cli.py`, `check_gemini_crop.py`, `list_gemini_models.py`)
are not built yet — see §8.

A Gemini key goes in a git-ignored `.env`: `GEMINI_API_KEY=...`.

---

## 7. Tests

`pytest` (testpaths=`tests/`): the two Gemini integration tests hit the real API
(auto-skipped without a `.env` key); everything else is offline.
- `tests/mcp_servers/` — the two servers register their tools, return the right
  canned data, shared tools stay consistent, forecast clamps, logging works.
- `tests/agents/test_engine.py` — the engine over HTTP with a scripted actor:
  access-grant filtering, real MCP data flowing, call/result pairing,
  `provider_raw` recorded, ungranted-tool error, max-steps guard, per-turn
  policy assembly + runtime `set`, memory injection.
- `tests/agents/test_gemini_render.py` — offline: the `_render` rule — real calls
  replay verbatim (function_call + function_response), injected/synthetic turns
  render as plain text (never synthesized function parts).
- `tests/agents/test_watcher.py` — offline: silent baseline, change → notify with
  old/new, no-change stays silent, tool error is a reading not a crash, run-loop
  stops on event.
- `tests/agents/test_gemini_integration.py` — real Gemini end-to-end (smoke test
  + a strict test that Gemini actually calls MCP tools, gets real data back, and
  replies with genuine text); loads the key from `.env`, auto-skipped without one.
The `mcp_urls` session fixture (conftest) starts the servers for the run.

---

## 8. Not built yet / next

- **A2A layer** — agent-to-agent messaging (the horizontal channel and the
  eventual attack surface). The `on_message_observed` hook and `DefensePolicy`
  runtime-swap are already in place for it.
- **Other roles** — Climate / Soil / Irrigation / Supervisor (roles as data,
  same engine).
- **The experiment** — infectious-prompt injection, the 4 defenses ("tax"),
  robustness-vs-cooperation metrics, an LLM judge.
- **Convenience CLIs** — `crop_agent_cli.py` (interactive Crop-agent tester),
  `check_gemini_crop.py` (normal-vs-attack Gemini probe), and
  `list_gemini_models.py` (model lister). Described in earlier drafts but not
  written yet; `check_mcp_http.py` + `pytest` cover their ground for now.
- **(Resolved)** Gemini "stops after one tool call" — diagnosed as Gemini
  intermittently returning a contentless reply (one empty text part,
  `finish_reason=STOP`) right after a function-response turn. Fixed in
  `GeminiActor`: transient HTTP errors (429/5xx) retry at the transport level
  (`HttpRetryOptions`), and an empty reply is retried with a nudge turn appended
  to the request (resending the identical request stays stuck; the nudge never
  enters agent memory). Guarded by `test_gemini_calls_mcp_and_replies`.
