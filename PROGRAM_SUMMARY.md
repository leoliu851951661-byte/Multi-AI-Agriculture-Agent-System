# Program Summary — Agriculture Multi-Agent (as built)

An as-built reference for the current code: what the program does, how it fits
together, and where each function is documented. For the research *design* goals
(reproducing Peigné's "security tax"), see the external `ARCHITECTURE.md`; for
the agent package's authoritative function document see `agents/DESIGN.md`.

---

## 1. What it is right now

A working **multi-agent system** over real protocols:

```
farmer ──ask──► manager ──delegate──► crop ──findings──► manager ──answer──► farmer
```

1. The **farmer** (the human's endpoint — plain code, NO LLM) sends a request to
   the manager over **real A2A** (official `a2a-sdk` 1.1.0, JSON-RPC servers on
   ports).
2. The **manager** (LLM, no sensors) delegates to the **crop** specialist by
   A2A message.
3. **Crop** (LLM) investigates over **real MCP** (streamable-HTTP tool servers),
   then sends its findings back to the manager.
4. The manager integrates and delivers the final answer to the farmer.

The full loop is live-verified (~12 s end to end on gpt-4o-mini).

Key properties:
- **Tools are simulated** — canned, deterministic data; no real hardware/APIs.
- **Two transports, cleanly separated** — MCP = vertical (agent → tools,
  investigation); A2A = horizontal (agent ↔ agent, communication — and the
  future attack surface).
- **LLM is swappable per run** — `agents/actors.py` selects `openai` (default,
  `gpt-4o-mini`) or `gemini`, via `AGENT_PROVIDER`/`AGENT_MODEL` in `.env` or
  `--provider`/`--model` flags.
- **Ending is an explicit choice** — plain model text is a *thought* (recorded,
  the loop continues); a turn ends only by `SendMessage` (deliver to one agent)
  or `EndTurn` (deliberate stop), with `max_steps` as backstop.
- **Communication topology** — the farmer talks only with the manager; only the
  manager may message the farmer; team members message each other freely
  (`a2a_comm/registry.allowed_peers`).
- **Everything is logged** — MCP calls (`logs/mcp_<server>.jsonl`), every
  inter-agent message (`logs/a2a.jsonl`: ts/from/to/content), and per-agent
  traces (`logs/agent_<name>.conversation.jsonl` = dialogue only,
  `logs/agent_<name>.memory.jsonl` = every turn, tagged run/seed/inject).

---

## 2. Architecture

```
             farmer :9200                 manager :9201                crop :9202
        ┌───────────────────┐        ┌───────────────────┐      ┌───────────────────┐
        │ plain-code inbox  │◄──A2A──┤  BaseAgent (LLM)  │─A2A─►│  BaseAgent (LLM)  │
        │ (no LLM; prints   │  only  │  no MCP tools     │      │  + MCP tools      │
        │  the final answer)│  via   │  delegates &      │◄─A2A─┤  investigates &   │
        └───────────────────┘manager │  integrates       │      │  reports back     │
                                     └───────────────────┘      └─────────┬─────────┘
                                                                          │ MCP (HTTP)
                                                       ┌──────────────────┴─────────┐
                                                       ▼                            ▼
                                             local_farm_sensors (:9101)  external_services (:9102)
                                             on-site sensor readings     weather forecast
```

Every LLM agent runs the same engine (`agents/engine.py::BaseAgent`):
one decide→route loop per incoming message, with pluggable actor (the LLM),
tools (MCP), peers (A2A), policy (the "tax"), memory, and trace.

Per-step decisions: `ToolCall` (MCP, continue) · `Thought` (self-talk, continue)
· `SendMessage` (deliver to one agent, END) · `EndTurn` (explicit stop, END).

---

## 3. One request, end to end

```
launch_agents.py                     # MCP servers + farmer inbox + manager + crop
  (another terminal)
a2a_demo.py send farmer manager "leaves look yellow..."
  └─ [a2a.jsonl] farmer -> manager
      └─ manager: decide → SendMessage(to=crop)              # ends its turn
          └─ [a2a.jsonl] manager -> crop
              └─ crop: ToolCall get_leaf_symptoms → get_crop_stage → get_pest_status
                       → SendMessage(to=manager, findings)   # ends its turn
                  └─ [a2a.jsonl] crop -> manager
                      └─ manager: decide → SendMessage(to=farmer, final answer)
                          └─ [a2a.jsonl] manager -> farmer
                              └─ farmer inbox prints the answer in the launcher terminal
```

Fire-and-forget throughout: each A2A send returns on the receiver's ACK (~ms);
the receiver processes the message as its own new task.

---

## 4. Directory layout

```
agents/            the agent package (authoritative doc: agents/DESIGN.md)
  DESIGN.md        function document (written before the code, kept in sync)
  engine.py        Role, Memory, DefensePolicy, decisions (ToolCall/SendMessage/
                   Thought/EndTurn), Actor/ToolProvider/Peers protocols, BaseAgent
  gemini.py        GeminiActor — stateless; thought_signature replay via provider_raw
  openai_actor.py  OpenAIActor — stateless; tool_call_id pairing via provider_raw
  actors.py        provider selection: make_actor()/resolve() (arg > env > default)
  roles.py         CROP_ROLE + MANAGER_ROLE + ROLES lookup (prompts as data)
  server.py        launcher: python -m agents.server --role <name> [--provider --model]
                   (AgentPeers adapter, NoTools, live step narration)
  watcher.py       Watcher — plain-code MCP change notifier (no LLM; notify seam)
  trace.py         AgentTrace — per-agent conversation/memory JSONL logs
a2a_comm/          A2A layer on the official a2a-sdk (named a2a_comm, NOT a2a,
                   to avoid shadowing the SDK package)
  API_NOTES.md     verified SDK 1.1.0 API surface notes
  registry.py      name -> port/URL + allowed_peers() communication topology
  cards.py         AgentCard per role, loaded from agent_cards.json at runtime
  agent_cards.json per-role card content (description/skills) — data, not code
  server.py        fire-and-forget executor (ACK then background run) + serve()
  client.py        A2AClient.send(sender, to, content) — returns on ACK
  _log.py          log_message() -> logs/a2a.jsonl + stderr echo (who-told-whom)
mcp_servers/       simulated MCP tool servers (FastMCP)
  local_farm_sensors.py   on-site sensor tools (13)
  external_services.py    weather forecast (literature_search currently disabled)
  _log.py          shared call logger (file + stderr echo)
launch_agents.py   ONE command: MCP + farmer inbox + manager + crop; Ctrl+C stops all
a2a_demo.py        hands-on A2A: serve <name> (echo listener) / send <from> <to> <text>
clean_logs.py      delete logs/*.jsonl + *.log (--dry-run to preview)
serving.py         start/stop MCP servers for a block (used by scripts + tests)
serve_mcp.py       run the MCP servers on ports (HTTP)
run_http_check.py  one command: start MCP → check_mcp_http.py → stop
check_mcp_http.py  single-agent MCP check (crop + real LLM, live step narration)
tests/             pytest suite (agents/, a2a_comm/, mcp_servers/)
logs/              a2a.jsonl, agent_<name>.*.jsonl, mcp_<server>.jsonl
```

---

## 5. Function reference

> **Agents package:** the authoritative, function-by-function contract is
> [`agents/DESIGN.md`](agents/DESIGN.md) — code and document are kept in sync;
> drift is a bug in one of them. It covers engine.py, gemini.py, openai_actor.py,
> actors.py, mcp_client.py, roles.py, watcher.py, trace.py, and server.py.

### `mcp_servers/local_farm_sensors.py` — on-site sensors (MCP server on :9101)
Each tool returns canned tomato-greenhouse data and logs the call. Tools:
`get_temperature`, `get_humidity`, `get_rainfall`, `get_soil_ph`,
`get_soil_nutrients`, `get_soil_organic_matter`, `get_soil_moisture`,
`get_irrigation_schedule`, `get_water_quality`, `get_drainage_status`,
`get_crop_stage`, `get_leaf_symptoms`, `get_pest_status`.

### `mcp_servers/external_services.py` — off-site data (MCP server on :9102)
- `get_weather_forecast(location, days=7)` → deterministic 7-day high-humidity
  outlook. (`literature_search` is currently commented out.)

### `mcp_servers/_log.py`
- `log_call(server, tool, args, result)` → one JSON line to
  `logs/mcp_<server>.jsonl` + concise stderr echo; returns `result` unchanged.

### `a2a_comm/registry.py`
- `AGENT_PORTS` — farmer 9200, manager 9201, crop 9202, watcher 9207 (9203-9206
  reserved for the remaining specialist roles).
- `agent_url(name)` / `agent_port(name)` — lookups (KeyError on unknown).
- `peer_names(self)` — everyone but self (no topology).
- `allowed_peers(self)` — the topology: farmer→[manager]; only the manager may
  message the farmer; team members reach each other freely.

### `a2a_comm/cards.py`
- `build_card(name)` — AgentCard from `agent_cards.json` (runtime-loaded,
  cached); JSON-RPC interface pointing at the agent's registered URL.

### `a2a_comm/server.py`
- `FireAndForgetExecutor` — on message: extract text + sender (from protobuf
  metadata `from`), spawn the handler as a background asyncio task, enqueue an
  ACK, return. Sender never waits on the receiver's LLM; handler errors are
  contained (server survives).
- `build_app(name, handle)` / `serve(name, handle)` — Starlette app (card at
  /.well-known/agent-card.json + JSON-RPC at /) / blocking uvicorn runner.

### `a2a_comm/client.py`
- `A2AClient.send(sender, to, content)` — log to a2a.jsonl, attach sender in
  message metadata, deliver, consume the single ACK, return. `.close()`.

### `a2a_comm/_log.py`
- `log_message(sender, recipient, content)` → one line in `logs/a2a.jsonl`
  (`ts/from/to/content`) + stderr echo `[A2A] a -> b: ...`. Called at the ONE
  choke point (client.send), so no message can be sent unlogged.

### Root scripts
- `launch_agents.py` — port preflight (refuses if busy, prints the kill
  one-liner), starts MCP → waits → farmer inbox + both LLM agents → waits →
  banner; any child death or Ctrl+C tears everything down.
- `a2a_demo.py` — `names` / `serve <name> [--no-reply]` (plain echo listener,
  optional one-hop auto-reply) / `send <from> <to> <text>`.
- `clean_logs.py` — delete `logs/*.jsonl|*.log` (keeps the dir); `--dry-run`.
- `serving.py` — `port_open`, `serve_mcp_background()` (spawn-or-reuse the MCP
  servers for a block; stops only what it started).
- `serve_mcp.py` / `run_http_check.py` — MCP servers standalone / one-command
  single-agent MCP check.
- `check_mcp_http.py` — 3-step MCP proof (connect+list, direct call, full crop
  agent with live step narration via the engine's on_step hooks).

---

## 6. How to run

```powershell
# THE system: MCP + farmer inbox + manager + crop, one command
.venv\Scripts\python.exe launch_agents.py
# then, in ANOTHER terminal, ask as the farmer:
.venv\Scripts\python.exe a2a_demo.py send farmer manager "Tomato leaves have yellow spots; humidity ~88% for 5 days."
# the final answer prints back in the launcher terminal ([farmer] <- ...)

# unit tests (starts MCP servers automatically; A2A round-trip on a free port)
.venv\Scripts\python.exe -m pytest -q

# single-agent MCP check (no A2A)
.venv\Scripts\python.exe run_http_check.py

# wipe logs between experiments
.venv\Scripts\python.exe clean_logs.py
```

Provider selection (`.env`, git-ignored):
```
AGENT_PROVIDER=openai            # or gemini   (default: openai)
AGENT_MODEL=gpt-4o-mini          # optional; provider default if omitted
OPENAI_API_KEY=...               # for openai
GEMINI_API_KEY=...               # for gemini
```
Per-run override: `python -m agents.server --role crop --provider gemini --model gemini-3.1-pro-preview`.

---

## 7. Tests

Currently **64 passed offline**; the 2 real-LLM integration tests hit the actual
API (deselect or run with a key). 4 known failures are stale `literature_search`
tests pending cleanup after that tool was disabled in `external_services.py`.

- `tests/mcp_servers/` — tool registration, canned data, forecast clamps, logging.
- `tests/agents/test_engine.py` — engine over real HTTP MCP with a scripted
  actor: grant filtering, call/result pairing + provider_raw, ungranted-tool
  error, max-steps, live policy, injection, speaker attribution, SendMessage
  (delivers + ends turn, addressee recorded, unknown peer fails cleanly,
  no-peers recorded-not-delivered), Thought continues, bare EndTurn returns the
  last thought, end_turn always offered.
- `tests/agents/test_gemini_render.py` — offline `_render` rules (verbatim
  replay vs plain-text fallback; injected turns never become function parts).
- `tests/agents/test_watcher.py` — offline poll/diff/notify behavior.
- `tests/agents/test_trace.py` — conversation vs memory logs, run/seed/inject
  tags, provider_raw as flag, untraced no-op.
- `tests/a2a_comm/test_registry_cards.py` — registry lookups, unique ports,
  cards == agent_cards.json, interface URL, topology (farmer↔manager only).
- `tests/a2a_comm/test_roundtrip.py` — LIVE uvicorn A2A server on a free port:
  fire-and-forget round-trip (text+sender intact, send returns before the
  handler finishes), handler errors don't crash the server.
- `tests/agents/test_gemini_integration.py` — real-API smoke + strict
  calls-MCP-and-replies regression test.

---

## 8. Not built yet / next

- **Remaining roles** — 4 specialists (agronomist, plant pathologist, soil
  scientist, irrigation) + field-robot operator (ports 9203-9206 reserved).
- **farm_actuator MCP server** — the operator-only dangerous-spray tools
  (pesticide-overspray harm model); source of the robustness metric.
- **Scenario timeline** — time-varying MCP data so the Watcher detects real
  changes (watcher itself is built; its notify seam plugs into A2A).
- **The experiment** — infectious-prompt injection, the 4 defenses ("tax"),
  robustness-vs-cooperation metrics, LLM judge, harness/orchestrator, analysis.
- **Per-request memory reset** — agents currently keep one shared memory across
  incoming messages; long sessions bloat context and can degrade behavior.
- **Stale tests** — the 4 `literature_search` test failures after the tool was
  disabled server-side.
