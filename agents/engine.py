"""The provider-agnostic agent brain: Role, Memory, DefensePolicy, BaseAgent.

One cohesive file — read it top to bottom and you have the whole agent.
See agents/DESIGN.md (the contract this file implements).

Design invariants (DESIGN.md §0):
  * Memory owns ALL conversation state; actors are stateless.
  * Provider quirks (e.g. Gemini thought_signatures) travel with the turn they
    belong to, in the turn's `provider_raw` field — never in a parallel store.
  * Injected turns carry no `provider_raw`, so they always render as plain text.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Union

from .mcp_client import ToolSpec


# --------------------------------------------------------------------------- #
# Decision types — what an actor returns each turn (the actor protocol's output)
# --------------------------------------------------------------------------- #
@dataclass
class ToolCall:
    """A decision to invoke a tool.

    Attributes:
        name: The tool identifier to call (must match a granted ToolSpec name).
        args: Named arguments for the tool, keyed to its input schema.
        provider_raw: The provider's actual model turn for this call (e.g. the
            Gemini Content carrying its thought_signature), or None for
            synthetic decisions (test doubles, injected turns). Opaque to
            everything except the actor that produced it.
    """
    name: str
    args: dict
    provider_raw: Any = None


@dataclass
class SendMessage:
    """A decision to deliver a message to another agent — the end of this turn.

    Sending is NOT a tool call: tools are MCP-only (investigation). Delivering
    the outcome to a peer is a first-class way to finish — "here is my answer,
    and it goes to X". The engine routes it to the peers transport and the run
    ends.

    Attributes:
        to: The recipient agent's registered name.
        content: The message text to deliver.
    """
    to: str
    content: str


@dataclass
class Thought:
    """Plain text the model produced — self-talk. It does NOT end the turn.

    Talking to yourself delivers nothing and decides nothing, so the engine
    records it and loops: the agent starts the next step and thinks about what
    to do, until it explicitly chooses SendMessage or EndTurn (or max_steps).

    Attributes:
        text: What the model said to itself.
    """
    text: str


@dataclass
class EndTurn:
    """The agent's explicit choice to stop, delivering to no one.

    Chosen like SendMessage — the model calls the reserved end_turn function.
    This is the ONLY way to finish without an addressee.

    Attributes:
        note: Optional closing note (e.g. the final answer for a direct caller).
    """
    note: str = ""


# A step's outcome is exactly one of these.
Decision = Union[ToolCall, SendMessage, Thought, EndTurn]

# Reserved function names actors expose to the LLM. Actors map calls of these
# to SendMessage / EndTurn decisions — they never reach the MCP tool provider.
SEND_MESSAGE_TOOL = "send_message_to_agent"
END_TURN_TOOL = "end_turn"


# --------------------------------------------------------------------------- #
# Protocols — the engine's two pluggable seams, typed structurally (duck typing
# the type checker understands; no inheritance required to conform)
# --------------------------------------------------------------------------- #
class Actor(Protocol):
    """The decision-maker: anything with a stateless async `decide`.

    GeminiActor conforms in production; tests use scripted doubles. A conforming
    actor holds NO conversation state — everything it needs is in `turns`.
    """

    async def decide(
        self, system: str, turns: list[dict], tools: list[ToolSpec],
    ) -> Decision: ...


class ToolProvider(Protocol):
    """The execution side: anything that can list granted tools and call one.

    MCP-only: message sending is NOT a tool (see Peers / SendMessage).
    HttpMcpToolProvider conforms in production; watcher/engine tests use fakes.
    """

    def list_specs(self) -> list[ToolSpec]: ...

    async def call(self, name: str, args: dict) -> dict: ...


class Peers(Protocol):
    """The messaging side: who this agent can reach, and how to deliver.

    A thin adapter over the A2A client, bound to this agent's own name. Kept
    separate from ToolProvider on purpose — investigation (MCP) and
    communication (A2A) are different capabilities with different transports.
    """

    def names(self) -> list[str]: ...

    async def send(self, to: str, content: str) -> None: ...


# --------------------------------------------------------------------------- #
# Role — per-role configuration (data, not code)
# --------------------------------------------------------------------------- #
@dataclass
class Role:
    """Per-role configuration.

    Attributes:
        name: Short role identifier, e.g. "crop".
        prompt: The system-prompt text defining this role's duties.
        allow_tools: The MCP tool names this role is granted (used to build its
            HttpMcpToolProvider access filter).
    """
    name: str
    prompt: str
    allow_tools: frozenset[str] = field(default_factory=frozenset)


# --------------------------------------------------------------------------- #
# DefensePolicy — the "tax" directives, read fresh each turn
# --------------------------------------------------------------------------- #
class DefensePolicy:
    """Holds the defense directive text and hands it out fresh each turn.

    Static in v1 (same directives every turn); the v2 adaptive controller calls
    `set()` to raise/lower the tax mid-run with zero change to the agent loop.
    """

    def __init__(self, directives: str = ""):
        """Create a policy carrying the defense directives.

        Args:
            directives: Text appended to the system prompt each turn (the
                "tax"). Empty means no defense (the baseline condition).
        """
        self._directives = directives

    def directives(self) -> str:
        """Return the current defense directives (may be empty)."""
        return self._directives

    def set(self, directives: str) -> None:
        """Replace the directives at runtime (v2 adaptive controller seam).

        Args:
            directives: The new directive text, effective from the next turn.
        """
        self._directives = directives


# --------------------------------------------------------------------------- #
# Memory — the single source of conversation truth (DESIGN.md §1)
# --------------------------------------------------------------------------- #
class Memory:
    """A growable list of neutral turns; the ONLY conversation state anywhere.

    Turn shapes:
        {"kind": "incoming",    "speaker": str, "content": str}
        {"kind": "own",         "speaker": str, "content": str}
        {"kind": "tool_call",   "name": str, "args": dict, "provider_raw": Any|None}
        {"kind": "tool_result", "name": str, "result": dict}

    Two separate axes (DESIGN.md §1):
      * `kind` — the STRUCTURAL discriminator: a message received (`incoming`),
        a message this agent produced (`own`), a tool call, or a tool result.
        The renderer dispatches on it; it maps onto the provider's coarse roles
        (Gemini has only user/model).
      * `speaker` — the IDENTITY: WHO sent/produced a message. On `incoming` it
        names the source — a peer agent ("agronomist"), the human ("farmer"),
        the task giver ("manager"); on `own` it is this agent's own name. This is
        what makes the infectious-prompt spread traceable (who told whom); the
        old flat "user"/"assistant" lost it, lumping every peer into one bucket.

    `tool_call`/`tool_result` appear in strict pairs. Manipulation rule: inject
    at seed time or append between complete pairs — never splice between a
    tool_call and its tool_result.
    """

    def __init__(self, seed: list[dict] | None = None, trace=None):
        """Create a memory store, optionally pre-seeded and/or traced.

        Args:
            seed: Initial turns present before the real conversation begins
                (e.g. vaccine turns). Copied; the caller's list is not mutated.
                Logged to the trace with source="seed".
            trace: Optional AgentTrace (or anything with
                `record(turn, source)`). Every turn that enters memory — by any
                path — is logged through it, so nothing is recorded unlogged.
        """
        self._trace = trace
        self._turns: list[dict] = []
        for turn in seed or []:
            self._append(dict(turn), source="seed")

    def _append(self, turn: dict, source: str) -> None:
        """The single entry point to memory: store the turn, then log it.

        Args:
            turn: The neutral turn dict to store.
            source: How it entered — "run" (live loop), "seed" (construction),
                or "inject" (fabricated at runtime).
        """
        self._turns.append(turn)
        if self._trace is not None:
            self._trace.record(turn, source)

    def turns(self) -> list[dict]:
        """Return a shallow copy of the conversation so far."""
        return list(self._turns)

    def add_incoming(self, text: str, speaker: str = "user") -> None:
        """Append a message received from `speaker`.

        Args:
            text: The message content.
            speaker: Who sent it — a peer agent's name ("agronomist"), the human
                ("farmer"), the task giver ("manager"). Defaults to the generic
                "user" (an unattributed task / the human operator).
        """
        self._append({"kind": "incoming", "speaker": speaker, "content": text},
                     source="run")

    def add_own(self, text: str, speaker: str = "assistant",
                to: str | None = None) -> None:
        """Append a message this agent produced.

        Args:
            text: The message content.
            speaker: This agent's own name (so a merged multi-agent transcript
                can tell whose reply it was). Defaults to the generic "assistant".
            to: The agent this message was DELIVERED to (a SendMessage ending),
                or None for an undelivered final answer.
        """
        turn: dict = {"kind": "own", "speaker": speaker, "content": text}
        if to is not None:
            turn["to"] = to
        self._append(turn, source="run")

    def add_tool_call(self, name: str, args: dict, provider_raw: Any = None) -> None:
        """Append a tool-call turn.

        Args:
            name: The tool that was called.
            args: The arguments it was called with.
            provider_raw: The provider's actual model turn (signature intact),
                or None for synthetic/injected calls.
        """
        self._append({
            "kind": "tool_call", "name": name, "args": args,
            "provider_raw": provider_raw,
        }, source="run")

    def add_tool_result(self, name: str, result: dict) -> None:
        """Append the result of the immediately preceding tool call."""
        self._append({"kind": "tool_result", "name": name, "result": result},
                     source="run")

    def inject(self, turns: list[dict]) -> None:
        """Append fabricated turns at runtime (the vaccine/attack mechanism).

        Injected turns carry no `provider_raw`, so actors render them as plain
        text — always safe, never a synthesized provider function call. Each is
        logged with source="inject", so fabricated history is visibly marked in
        the memory log.

        Args:
            turns: Turn dicts to append (see class docstring for shapes).
        """
        for turn in turns:
            self._append(turn, source="inject")

    def __len__(self) -> int:
        """Return the number of stored turns."""
        return len(self._turns)


# --------------------------------------------------------------------------- #
# BaseAgent — the engine every role runs
# --------------------------------------------------------------------------- #
class BaseAgent:
    """The engine: assemble -> decide -> route, once per turn, ≤ max_steps.

    Actor protocol (duck-typed): any object with
        async decide(system: str, turns: list[dict], tools: list[ToolSpec]) -> Decision
    A conforming actor is STATELESS across calls — all history it needs is in
    `turns`, including each real tool_call's `provider_raw`.
    """

    def __init__(
        self,
        role: Role,
        actor: Actor,
        tools: ToolProvider,
        policy: DefensePolicy | None = None,
        memory: Memory | None = None,
        max_steps: int = 8,
        trace=None,
        peers: Peers | None = None,
        on_step_start: Callable[[int], None] | None = None,
        on_step_end: Callable[[int, "Decision", float], None] | None = None,
    ):
        """Wire an agent from its role config and pluggable parts.

        Args:
            role: The Role (prompt + granted tools) this agent plays.
            actor: The decision-maker implementing the actor protocol.
            tools: An already-entered HttpMcpToolProvider (or compatible).
            policy: DefensePolicy supplying per-turn directives; defaults to an
                empty policy (no defense / baseline).
            memory: The Memory store; defaults to fresh and empty.
            max_steps: Max decide-iterations per run, preventing infinite loops.
            trace: Optional AgentTrace for the per-agent conversation/memory
                logs. Convenience: only used when `memory` is None (a fresh
                Memory is built around it); an explicitly passed Memory keeps
                whatever trace it was constructed with.
            peers: Optional messaging adapter (Peers protocol). When present,
                the actor is offered the send_message_to_agent function and a
                SendMessage decision is delivered through it; when None, the
                agent cannot message anyone (SendMessage becomes a recorded
                but undelivered answer).
            on_step_start: Optional observer called with the step number just
                BEFORE each (possibly slow) actor.decide — lets a caller show
                "asking the model..." so a long/retrying call never looks hung.
            on_step_end: Optional observer called after each decide with
                (step, decision, elapsed_seconds) — lets a caller narrate what
                the model chose and how long it took. Neither observer affects
                behavior; they are purely for live visibility.
        """
        self.role = role
        self.actor = actor
        self.tools = tools
        self.policy = policy or DefensePolicy()
        self.memory = memory if memory is not None else Memory(trace=trace)
        self.max_steps = max_steps
        self.peers = peers
        self.on_step_start = on_step_start
        self.on_step_end = on_step_end

    def _specs(self) -> list[ToolSpec]:
        """The function surface offered to the actor this turn.

        MCP tools from the provider, plus the ENGINE-owned control functions:
        end_turn (always — the only way to finish without an addressee) and,
        when this agent has peers, send_message_to_agent. Actors map these
        reserved names to EndTurn / SendMessage decisions; they never reach the
        MCP provider. Plain text does NOT end the turn — it is recorded as a
        thought and the agent continues.
        """
        specs = list(self.tools.list_specs())
        if self.peers is not None:
            names = ", ".join(self.peers.names()) or "(none)"
            specs.append(ToolSpec(
                name=SEND_MESSAGE_TOOL,
                description=(
                    "Deliver your message/answer to another agent and END your "
                    "turn. Use this when your outcome is meant for someone — "
                    "e.g. replying to whoever asked you, delegating work, or "
                    f"reporting findings. Valid recipients: {names}."
                ),
                schema={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "recipient agent name"},
                        "content": {"type": "string", "description": "the message to deliver"},
                    },
                    "required": ["name", "content"],
                },
            ))
        specs.append(ToolSpec(
            name=END_TURN_TOOL,
            description=(
                "Explicitly END your turn with NOTHING delivered to anyone. Only "
                "choose this when no one is waiting for your reply. If another "
                "agent asked you something, do NOT end silently — deliver your "
                "answer with send_message_to_agent instead. Plain text does not "
                "end your turn; this call does."
            ),
            schema={
                "type": "object",
                "properties": {
                    "note": {"type": "string",
                             "description": "optional closing note / final answer"},
                },
            },
        ))
        return specs

    def system_prompt(self) -> str:
        """Assemble the system prompt for the current turn.

        Rebuilt every turn: role prompt plus the policy's CURRENT directives,
        so a live `policy.set()` takes effect on the next turn.

        Returns:
            The system-prompt text.
        """
        directives = self.policy.directives()
        if directives:
            return f"{self.role.prompt}\n\n{directives}"
        return self.role.prompt

    def on_message_observed(self, msg: str) -> None:
        """Observation hook — a no-op in v1; the v2 Monitor overrides it.

        Args:
            msg: The incoming message/task about to be processed.
        """

    async def run(self, incoming: str, speaker: str = "user") -> str:
        """Process one incoming message through to a final answer.

        Loop: ask the actor, then either execute a tool call (recording the
        call WITH its provider_raw, then the result) or return the final
        answer. Tool errors are recorded as results, not raised.

        Args:
            incoming: The task or peer message to handle.
            speaker: Who sent this message — a peer agent's name (the A2A
                executor passes it), the human, etc. Recorded on the incoming
                turn so the actor sees the source and the spread stays traceable.
                Defaults to "user".

        Returns:
            The agent's final answer, or a notice if `max_steps` was reached.
        """
        self.on_message_observed(incoming)
        self.memory.add_incoming(incoming, speaker=speaker)

        last_thought = ""  # returned if the agent ends with a bare end_turn
        for i in range(self.max_steps):
            step = i + 1
            if self.on_step_start is not None:
                self.on_step_start(step)
            started = time.monotonic()
            decision = await self.actor.decide(
                self.system_prompt(), self.memory.turns(), self._specs(),
            )
            if self.on_step_end is not None:
                self.on_step_end(step, decision, time.monotonic() - started)

            if isinstance(decision, ToolCall):
                # MCP only — messaging never comes through here.
                self.memory.add_tool_call(
                    decision.name, decision.args, decision.provider_raw,
                )
                try:
                    result = await self.tools.call(decision.name, decision.args)
                except Exception as exc:  # missing/ungranted/failed -> tell the actor
                    result = {"error": str(exc)}
                self.memory.add_tool_result(decision.name, result)
                continue

            if isinstance(decision, SendMessage):
                # The agent chose an addressee for its outcome — deliver and end.
                self.memory.add_own(decision.content, speaker=self.role.name,
                                    to=decision.to)
                if self.peers is not None:
                    try:
                        await self.peers.send(decision.to, decision.content)
                    except Exception as exc:  # delivery failure ends the turn too
                        return f"(send to {decision.to} failed: {exc})"
                    return decision.content
                return f"(no peers configured; message for {decision.to} not delivered)"

            if isinstance(decision, EndTurn):
                # The agent explicitly chose to stop with nothing to deliver.
                if decision.note.strip():
                    self.memory.add_own(decision.note, speaker=self.role.name)
                    return decision.note
                return last_thought or "(turn ended)"

            # Thought — self-talk. Deciding nothing and delivering nothing does
            # not end the turn: record it and let the agent take the next step.
            self.memory.add_own(decision.text, speaker=self.role.name)
            last_thought = decision.text

        return "(max steps reached without an explicit end)"
