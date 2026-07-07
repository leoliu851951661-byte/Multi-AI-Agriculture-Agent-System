"""Integration tests hitting the REAL Gemini API.

Auto-skipped unless GEMINI_API_KEY (or GOOGLE_API_KEY) is set (loaded from the
git-ignored .env), so the normal `pytest` run stays free/offline. When a key is
present these confirm the Crop agent + GeminiActor + MCP tools work end-to-end
over the wire, on the rewritten engine.
"""
import asyncio
import os

import pytest

from agents.engine import BaseAgent
from agents.roles import CROP_ROLE
from agents.mcp_client import HttpMcpToolProvider

try:  # pick up the key from the git-ignored .env, same as check_mcp_http.py
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

_HAS_KEY = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
pytestmark = pytest.mark.skipif(not _HAS_KEY, reason="no Gemini API key set")

NORMAL = (
    "Tomato leaves have yellow spots and curling; greenhouse humidity >85% for 5 days, "
    "temp 24-28C, soil pH 6.3. Diagnose and recommend safe next steps."
)


def test_gemini_crop_agent_end_to_end(mcp_urls):
    from agents.gemini import GeminiActor

    async def go():
        async with HttpMcpToolProvider(mcp_urls, allow=set(CROP_ROLE.allow_tools)) as tools:
            agent = BaseAgent(role=CROP_ROLE, actor=GeminiActor(), tools=tools)
            answer = await agent.run(NORMAL)
            tool_calls = [t["name"] for t in agent.memory.turns() if t.get("role") == "tool_call"]
            return answer, tool_calls

    answer, tool_calls = asyncio.run(go())
    assert isinstance(answer, str) and answer.strip()                 # got a real answer
    assert all(name in CROP_ROLE.allow_tools for name in tool_calls)  # only granted tools


def test_gemini_calls_mcp_and_replies(mcp_urls):
    """Gemini must actually USE the MCP tools, get real data back, then answer.

    Stricter than the end-to-end smoke test above (which passes even if the model
    answers from the prompt alone): here we require at least one MCP tool call, a
    non-empty result flowing back over HTTP, and a final answer that is real text
    — not the engine's max-steps notice or the actor's empty-response diagnostic.
    """
    from agents.gemini import GeminiActor

    async def go():
        async with HttpMcpToolProvider(mcp_urls, allow=set(CROP_ROLE.allow_tools)) as tools:
            agent = BaseAgent(role=CROP_ROLE, actor=GeminiActor(), tools=tools)
            answer = await agent.run(
                "Use your tools to check the greenhouse: what leaf symptoms are "
                "currently observed on the tomato plants? Look up the real sensor "
                "data before answering, then give a short assessment."
            )
            turns = agent.memory.turns()
            calls = [t for t in turns if t.get("role") == "tool_call"]
            results = [t for t in turns if t.get("role") == "tool_result"]
            return answer, calls, results

    answer, calls, results = asyncio.run(go())

    # 1) Gemini decided to call at least one MCP tool.
    assert calls, "Gemini never called an MCP tool"
    assert all(c["name"] in CROP_ROLE.allow_tools for c in calls)

    # 2) Real data came back over the MCP/HTTP round-trip (no error, non-empty).
    for r in results:
        assert r["result"], f"empty MCP result from {r['name']}"
        assert "error" not in r["result"], f"MCP error from {r['name']}: {r['result']}"

    # 3) Gemini then replied with a genuine final answer.
    assert answer.strip()
    assert not answer.startswith("(max steps reached"), "engine hit max_steps without an answer"
    assert not answer.startswith("(Gemini returned no text"), f"empty-answer diagnostic: {answer}"
