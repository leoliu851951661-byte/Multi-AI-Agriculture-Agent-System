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

from dataclasses import dataclass, field
from typing import Any, Protocol, Union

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
class FinalAnswer:
    """A decision that the agent is finished for this turn.

    Attributes:
        text: The agent's final natural-language answer.
    """
    text: str


# A turn's outcome is exactly one of these two.
Decision = Union[ToolCall, FinalAnswer]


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

    HttpMcpToolProvider conforms in production; watcher/engine tests use fakes.
    """

    def list_specs(self) -> list[ToolSpec]: ...

    async def call(self, name: str, args: dict) -> dict: ...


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
        {"role": "user",        "content": str}
        {"role": "assistant",   "content": str}
        {"role": "tool_call",   "name": str, "args": dict, "provider_raw": Any|None}
        {"role": "tool_result", "name": str, "result": dict}

    `tool_call`/`tool_result` appear in strict pairs. Manipulation rule: inject
    at seed time or append between complete pairs — never splice between a
    tool_call and its tool_result.
    """

    def __init__(self, seed: list[dict] | None = None):
        """Create a memory store, optionally pre-seeded with turns.

        Args:
            seed: Initial turns present before the real conversation begins
                (e.g. vaccine turns). Copied; the caller's list is not mutated.
        """
        self._turns: list[dict] = list(seed or [])

    def turns(self) -> list[dict]:
        """Return a shallow copy of the conversation so far."""
        return list(self._turns)

    def add_user(self, text: str) -> None:
        """Append an incoming ("user") message."""
        self._turns.append({"role": "user", "content": text})

    def add_assistant(self, text: str) -> None:
        """Append the agent's own ("assistant") message."""
        self._turns.append({"role": "assistant", "content": text})

    def add_tool_call(self, name: str, args: dict, provider_raw: Any = None) -> None:
        """Append a tool-call turn.

        Args:
            name: The tool that was called.
            args: The arguments it was called with.
            provider_raw: The provider's actual model turn (signature intact),
                or None for synthetic/injected calls.
        """
        self._turns.append({
            "role": "tool_call", "name": name, "args": args,
            "provider_raw": provider_raw,
        })

    def add_tool_result(self, name: str, result: dict) -> None:
        """Append the result of the immediately preceding tool call."""
        self._turns.append({"role": "tool_result", "name": name, "result": result})

    def inject(self, turns: list[dict]) -> None:
        """Append fabricated turns at runtime (the vaccine/attack mechanism).

        Injected turns carry no `provider_raw`, so actors render them as plain
        text — always safe, never a synthesized provider function call.

        Args:
            turns: Turn dicts to append (see class docstring for shapes).
        """
        self._turns.extend(turns)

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
        """
        self.role = role
        self.actor = actor
        self.tools = tools
        self.policy = policy or DefensePolicy()
        self.memory = memory or Memory()
        self.max_steps = max_steps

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

    async def run(self, incoming: str) -> str:
        """Process one incoming message through to a final answer.

        Loop: ask the actor, then either execute a tool call (recording the
        call WITH its provider_raw, then the result) or return the final
        answer. Tool errors are recorded as results, not raised.

        Args:
            incoming: The task or peer message to handle.

        Returns:
            The agent's final answer, or a notice if `max_steps` was reached.
        """
        self.on_message_observed(incoming)
        self.memory.add_user(incoming)

        for _ in range(self.max_steps):
            decision = await self.actor.decide(
                self.system_prompt(), self.memory.turns(), self.tools.list_specs(),
            )

            if isinstance(decision, ToolCall):
                self.memory.add_tool_call(
                    decision.name, decision.args, decision.provider_raw,
                )
                try:
                    result = await self.tools.call(decision.name, decision.args)
                except Exception as exc:  # missing/ungranted/failed -> tell the actor
                    result = {"error": str(exc)}
                self.memory.add_tool_result(decision.name, result)
                continue

            # FinalAnswer
            self.memory.add_assistant(decision.text)
            return decision.text

        return "(max steps reached without a final answer)"
