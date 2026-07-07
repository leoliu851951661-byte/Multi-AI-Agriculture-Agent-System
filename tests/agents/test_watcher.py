"""Offline unit tests for the Watcher agent (no LLM, no network).

A scripted fake provider feeds the watcher successive readings so we can drive
change / no-change without needing the MCP scenario timeline (deferred).
"""
import asyncio

from agents.watcher import Watcher


def run(coro):
    return asyncio.run(coro)


class FakeProvider:
    """Returns a preset sequence of readings per tool, one per poll."""

    def __init__(self, readings: dict[str, list]):
        # readings: tool -> list of successive results (one consumed per poll)
        self._readings = {k: list(v) for k, v in readings.items()}
        self._i = {k: 0 for k in readings}

    async def call(self, name, args):
        seq = self._readings[name]
        idx = min(self._i[name], len(seq) - 1)
        self._i[name] += 1
        return seq[idx]


def _collector():
    got = []

    async def notify(changes):
        got.append(changes)

    return got, notify


def test_first_poll_is_silent_baseline():
    got, notify = _collector()
    prov = FakeProvider({"get_humidity": [{"humidity_pct": 88}]})
    w = Watcher(prov, {"get_humidity": {}}, notify)
    changes = run(w.poll_once())
    assert changes == {}      # baseline only
    assert got == []


def test_change_triggers_notify_with_old_and_new():
    got, notify = _collector()
    prov = FakeProvider({"get_humidity": [{"humidity_pct": 88}, {"humidity_pct": 91}]})
    w = Watcher(prov, {"get_humidity": {}}, notify)

    async def go():
        assert await w.poll_once() == {}                    # baseline
        changes = await w.poll_once()                       # changed
        if changes:
            await notify(changes)
        return changes

    changes = run(go())
    assert changes == {"get_humidity": {"old": {"humidity_pct": 88}, "new": {"humidity_pct": 91}}}
    assert got == [changes]


def test_no_change_stays_silent():
    got, notify = _collector()
    prov = FakeProvider({"get_humidity": [{"humidity_pct": 88}, {"humidity_pct": 88}]})
    w = Watcher(prov, {"get_humidity": {}}, notify)

    async def go():
        await w.poll_once()
        return await w.poll_once()

    assert run(go()) == {}
    assert got == []


def test_tool_error_is_a_reading_not_a_crash():
    class Boom:
        async def call(self, name, args):
            raise RuntimeError("server down")

    got, notify = _collector()
    w = Watcher(Boom(), {"get_humidity": {}}, notify)
    # First poll baselines the error reading without raising.
    assert run(w.poll_once()) == {}


def test_run_loop_notifies_then_stops_on_event():
    got, notify = _collector()
    prov = FakeProvider({
        "get_humidity": [{"humidity_pct": 88}, {"humidity_pct": 91}, {"humidity_pct": 91}],
    })
    w = Watcher(prov, {"get_humidity": {}}, notify, interval=0.01)

    async def go():
        stop = asyncio.Event()
        task = asyncio.create_task(w.run(stop))
        await asyncio.sleep(0.05)   # let a few polls happen
        stop.set()
        await task

    run(go())
    assert len(got) >= 1
    assert got[0]["get_humidity"]["new"] == {"humidity_pct": 91}
