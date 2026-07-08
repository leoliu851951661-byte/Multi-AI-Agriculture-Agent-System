"""Offline unit tests for a2a_comm.registry and a2a_comm.cards.

No servers, no network: pure functions and the JSON-backed card specs. Pins the
registry lookups and that cards are built from agent_cards.json at runtime (the
externalized-data contract), not from hardcoded Python.
"""
import json
import pathlib

import pytest

from a2a_comm import registry
from a2a_comm.cards import build_card


# ----------------------------- registry ----------------------------------- #
def test_agent_url_and_port():
    assert registry.agent_url("crop") == f"http://{registry.HOST}:{registry.AGENT_PORTS['crop']}"
    assert registry.agent_port("crop") == registry.AGENT_PORTS["crop"]


def test_ports_are_unique():
    ports = list(registry.AGENT_PORTS.values())
    assert len(ports) == len(set(ports))          # no two agents share a port


def test_peer_names_excludes_self():
    peers = registry.peer_names("crop")
    assert "crop" not in peers
    assert set(peers) == set(registry.AGENT_PORTS) - {"crop"}


def test_unknown_agent_raises():
    with pytest.raises(KeyError):
        registry.agent_url("nonesuch")


# ------------------------------- cards ------------------------------------- #
def _raw_specs() -> dict:
    path = pathlib.Path(registry.__file__).with_name("agent_cards.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_card_content_comes_from_the_json_file():
    # The externalization contract: card text is loaded from agent_cards.json,
    # so what build_card produces must match the file exactly.
    raw = _raw_specs()
    for name, spec in raw.items():
        card = build_card(name)
        assert card.name == name
        assert card.description == spec["description"]
        assert [s.id for s in card.skills] == [s["id"] for s in spec["skills"]]


def test_card_interface_points_at_registered_url():
    card = build_card("crop")
    iface = card.supported_interfaces[0]
    assert iface.url == registry.agent_url("crop")
    assert iface.protocol_binding == "JSONRPC"


def test_card_declares_no_streaming():
    # We use the simple message/send path, not streaming.
    assert build_card("manager").capabilities.streaming is False


def test_unknown_card_name_raises():
    with pytest.raises(KeyError):
        build_card("nonesuch")


# ------------------------- communication topology --------------------------- #
def test_farmer_talks_only_with_manager():
    assert registry.allowed_peers("farmer") == ["manager"]


def test_only_manager_may_message_farmer():
    for name in registry.AGENT_PORTS:
        if name in ("farmer", "manager"):
            continue
        assert "farmer" not in registry.allowed_peers(name), name
    assert "farmer" in registry.allowed_peers("manager")


def test_team_members_can_message_each_other():
    # inter-specialist chatter stays open (the experiment's attack surface)
    crop_peers = registry.allowed_peers("crop")
    assert "manager" in crop_peers and "watcher" in crop_peers
    assert "crop" not in crop_peers          # never yourself
