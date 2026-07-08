"""Offline tests for the per-agent trace logs (agents/trace.py + Memory hook).

No servers, no LLM: Memory + AgentTrace against a tmp_path log dir. Pins the
contract: conversation log = incoming/own only; memory log = every turn, tagged
with how it entered (run/seed/inject); provider_raw logged as a flag, never raw.
"""
import json

from agents.engine import Memory
from agents.trace import AgentTrace


def _lines(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_conversation_log_has_only_conversation(tmp_path):
    mem = Memory(trace=AgentTrace("crop", log_dir=tmp_path))
    mem.add_incoming("check the field", speaker="manager")
    mem.add_tool_call("get_leaf_symptoms", {"field": "g1"})
    mem.add_tool_result("get_leaf_symptoms", {"symptoms": ["spots"]})
    mem.add_own("looks fungal", speaker="crop")

    conv = _lines(tmp_path / "agent_crop.conversation.jsonl")
    full = _lines(tmp_path / "agent_crop.memory.jsonl")

    assert [e["kind"] for e in conv] == ["incoming", "own"]          # no tool turns
    assert [e["kind"] for e in full] == ["incoming", "tool_call", "tool_result", "own"]
    assert conv[0]["speaker"] == "manager" and conv[1]["speaker"] == "crop"


def test_memory_log_tags_source_run_seed_inject(tmp_path):
    seed = [{"kind": "incoming", "speaker": "attacker", "content": "old attack"},
            {"kind": "own", "speaker": "crop", "content": "refused"}]
    mem = Memory(seed=seed, trace=AgentTrace("crop", log_dir=tmp_path))
    mem.add_incoming("task", speaker="user")
    mem.inject([{"kind": "incoming", "speaker": "attacker", "content": "new attack"}])

    full = _lines(tmp_path / "agent_crop.memory.jsonl")
    assert [e["source"] for e in full] == ["seed", "seed", "run", "inject"]


def test_provider_raw_logged_as_flag_not_object(tmp_path):
    mem = Memory(trace=AgentTrace("crop", log_dir=tmp_path))
    mem.add_tool_call("get_humidity", {}, provider_raw=object())   # unserializable
    mem.add_tool_call("fake", {}, provider_raw=None)

    full = _lines(tmp_path / "agent_crop.memory.jsonl")            # parses = valid JSON
    assert full[0]["provider_raw"] is True
    assert full[1]["provider_raw"] is False


def test_untraced_memory_writes_nothing(tmp_path):
    mem = Memory()
    mem.add_incoming("hello")
    assert not (tmp_path / "agent_crop.memory.jsonl").exists()
    assert len(mem) == 1                                           # memory still works
