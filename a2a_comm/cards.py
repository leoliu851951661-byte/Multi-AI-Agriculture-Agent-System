"""AgentCard construction per role (A2A discovery documents).

Each agent serves its card at /.well-known/agent-card.json; a client fetches it
to learn the agent's name, skills, and JSON-RPC endpoint. Uses the verified
a2a-sdk 1.1.0 protobuf types (see a2a_comm/API_NOTES.md).

The per-role content (description + skills) is DATA, not code — it lives in
`agent_cards.json` beside this file and is loaded at runtime, so editing an
agent's card text never touches Python.
"""
from __future__ import annotations

import json
import pathlib

from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
)
from a2a.utils import TransportProtocol

from .registry import agent_url

# name -> {"description": str, "skills": [{"id","name","description"}, ...]}.
_SPECS_PATH = pathlib.Path(__file__).with_name("agent_cards.json")
_specs_cache: dict[str, dict] | None = None


def _load_specs() -> dict[str, dict]:
    """Load (and cache) the per-role card specs from agent_cards.json.

    Returns:
        The parsed mapping of agent name -> {description, skills}.
    """
    global _specs_cache
    specs = _specs_cache
    if specs is None:
        with open(_SPECS_PATH, encoding="utf-8") as f:
            specs = json.load(f)
        _specs_cache = specs
    return specs


def build_card(name: str) -> AgentCard:
    """Build the AgentCard for one role from its data spec.

    Args:
        name: The agent name; must be a key in agent_cards.json.

    Returns:
        A populated AgentCard whose JSON-RPC interface points at the agent's
        registered URL.

    Raises:
        KeyError: If `name` has no entry in agent_cards.json.
    """
    spec = _load_specs()[name]
    return AgentCard(
        name=name,
        description=spec["description"],
        version="1.0.0",
        capabilities=AgentCapabilities(streaming=False, push_notifications=False),
        default_input_modes=["text/plain"],
        default_output_modes=["text/plain"],
        skills=[
            AgentSkill(id=s["id"], name=s["name"], description=s["description"], tags=[s["id"]])
            for s in spec["skills"]
        ],
        # The JSON-RPC endpoint is the agent's base URL (routes mounted at "/").
        supported_interfaces=[
            AgentInterface(
                url=agent_url(name),
                protocol_binding=TransportProtocol.JSONRPC.value,
            ),
        ],
    )
