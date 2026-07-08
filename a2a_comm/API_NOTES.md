# a2a-sdk 1.1.0 — verified API surface

Introspected from the installed package (2026-07-08), NOT from memory/web. Most
online examples show the dead pre-1.0 API; trust only what is below. Re-verify
with `python -c "import inspect, a2a..."` if the pin changes.

Package note: our code lives in **`a2a_comm/`**, never `a2a/` (a local `a2a`
would shadow the installed SDK).

## Types — protobuf messages (NOT pydantic)

`import a2a.types as T`

- `T.AgentCard(name, description, supported_interfaces, provider, version,
  documentation_url, capabilities, security_schemes, security_requirements,
  default_input_modes, default_output_modes, skills, signatures, icon_url)`
- `T.AgentSkill(id, name, description, tags, examples, input_modes,
  output_modes, security_requirements)`
- `T.AgentInterface(url, protocol_binding, tenant, protocol_version)`
- `T.AgentCapabilities(streaming, push_notifications, extensions,
  extended_agent_card)`
- `T.Message(message_id, context_id, task_id, role, parts, metadata, ...)`
  — **`metadata` exists** → carry the sender name here.
- `T.Role` enum: `ROLE_UNSPECIFIED=0, ROLE_USER=1, ROLE_AGENT=2`.
- `T.SendMessageRequest(tenant, message, configuration, metadata)`.

## Helpers — `import a2a.helpers as H`

- `H.new_text_message(text, media_type=None, context_id=None, task_id=None,
  role=ROLE_AGENT) -> Message`
- `H.get_message_text(message, delimiter="\n") -> str`
- `a2a.utils.AGENT_CARD_WELL_KNOWN_PATH == "/.well-known/agent-card.json"`
  (note: `agent-card.json`, hyphen — NOT `agent.json`)
- `a2a.utils.DEFAULT_RPC_URL == "/"`

## Server side

- `class MyExecutor(a2a.server.agent_execution.AgentExecutor)` — implement
  `async def execute(self, context: RequestContext, event_queue: EventQueue)`
  and `async def cancel(self, context, event_queue)`.
  - `RequestContext`: `.message`, `.metadata`, `.get_user_input()`,
    `.context_id`, `.task_id`.
  - `EventQueue.enqueue_event(event)` — enqueue a `Message` for a message-only
    (no-Task) reply → the ACK.
- `a2a.server.request_handlers.DefaultRequestHandler(agent_executor, task_store,
  agent_card, ...)` — **agent_card is REQUIRED** (my provisional design missed
  this).
- `a2a.server.tasks.InMemoryTaskStore()` — no required args.
- Routes → compose into a Starlette app:
  - `a2a.server.routes.create_agent_card_routes(agent_card,
    card_url="/.well-known/agent-card.json") -> list[Route]`
  - `a2a.server.routes.create_jsonrpc_routes(request_handler, rpc_url) -> list[Route]`
    — **rpc_url is REQUIRED** (use `"/"`).
  - `starlette.applications.Starlette(routes=card_routes + jsonrpc_routes)`,
    run with `uvicorn.run(app, host, port)`.

## Client side — `import a2a.client as C`

- `await C.create_client(agent: str | AgentCard, client_config=None, ...) -> Client`
  — **`create_client` is a coroutine** (await it). `agent` may be a base URL
  string; it fetches the card from the well-known path.
- `C.ClientConfig(streaming=True, polling=False, httpx_client=None,
  supported_protocol_bindings=[...], ...)`.
- `Client.send_message(request: SendMessageRequest) -> AsyncIterator[StreamResponse]`
  — **it is an async generator**: `async for resp in client.send_message(req): ...`.
  For fire-and-forget, consume the single ACK and stop.

## Fire-and-forget mapping (the one load-bearing idea)

Receiver's `execute()`:
1. `text = context.get_user_input()` (or `H.get_message_text(context.message)`).
2. `sender = context.message.metadata["from"]` (Struct), default "unknown".
3. `asyncio.create_task(handle(text, sender))` — the LLM loop runs AFTER we reply
   (keep a strong ref so it isn't GC'd).
4. `await event_queue.enqueue_event(H.new_text_message("ACK", role=ROLE_AGENT))`.
5. return → the JSON-RPC response completes; the sender unblocks in ms.

Sender's `send_message()`:
1. Build `msg = H.new_text_message(text, role=ROLE_USER)`; set
   `msg.metadata["from"] = sender`.
2. `req = T.SendMessageRequest(message=msg)`.
3. `async for _ in client.send_message(req): pass` — consume ACK, return.
