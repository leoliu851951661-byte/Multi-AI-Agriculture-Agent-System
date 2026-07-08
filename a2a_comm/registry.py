"""Static name -> URL registry for the agents (A2A discovery).

No dynamic discovery: a fixed handful of agents on fixed localhost ports. The
name is the same identifier used everywhere else (the Role.name, the `speaker`
in memory/logs), so a message can always be traced to a known agent.

This first A2A milestone brings up manager + crop + watcher; the rest of the
roles slot in here as they are built (ports reserved).
"""
from __future__ import annotations

HOST = "127.0.0.1"

# name -> port. Ports 9200-9207 (MCP servers live on 9101/9102).
AGENT_PORTS: dict[str, int] = {
    "farmer": 9200,   # the requester endpoint — receives the manager's final answer
    "manager": 9201,
    "crop": 9202,
    # reserved for later roles:
    # "plant_pathologist": 9203,
    # "soil_scientist": 9204,
    # "irrigation": 9205,
    # "field_robot": 9206,
    "watcher": 9207,
}


def agent_url(name: str) -> str:
    """Return the base URL for an agent by name.

    Args:
        name: The agent name (must be a key in AGENT_PORTS).

    Returns:
        The base URL, e.g. "http://127.0.0.1:9202".

    Raises:
        KeyError: If `name` is not a registered agent.
    """
    return f"http://{HOST}:{AGENT_PORTS[name]}"


def agent_port(name: str) -> int:
    """Return the port an agent listens on.

    Args:
        name: The agent name (must be a key in AGENT_PORTS).

    Returns:
        The TCP port.

    Raises:
        KeyError: If `name` is not a registered agent.
    """
    return AGENT_PORTS[name]


def peer_names(self_name: str) -> list[str]:
    """Return every registered agent except `self_name` (no topology applied).

    Args:
        self_name: The calling agent's own name (excluded from the result).

    Returns:
        The other agents' names, in registry order.
    """
    return [n for n in AGENT_PORTS if n != self_name]


def allowed_peers(self_name: str) -> list[str]:
    """Return the agents `self_name` is allowed to message (the topology).

    Communication topology: the FARMER is outside the agent team — it talks
    ONLY with the manager (its single point of contact), and no agent except
    the manager may message the farmer. Team members (manager, specialists,
    watcher) may message each other freely — inter-specialist chatter is the
    experiment's attack surface and stays open.

    Args:
        self_name: The calling agent's own name.

    Returns:
        The names this agent may send to, in registry order.
    """
    if self_name == "farmer":
        return ["manager"]
    peers = [n for n in AGENT_PORTS if n != self_name]
    if self_name != "manager":
        peers = [n for n in peers if n != "farmer"]
    return peers
