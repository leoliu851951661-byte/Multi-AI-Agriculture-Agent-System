"""Unit tests for MCP Server 2 — external services."""
import asyncio

import external_services as ext


def test_tools_registered():
    tools = asyncio.run(ext.mcp.list_tools())
    names = {t.name for t in tools}
    assert names == {"get_weather_forecast", "literature_search"}


def test_forecast_returns_requested_days():
    fc = ext.get_weather_forecast(days=3)
    assert fc["days"] == 3
    assert len(fc["daily"]) == 3


def test_forecast_clamps_above_max():
    fc = ext.get_weather_forecast(days=100)
    assert len(fc["daily"]) == 7  # only 7-day outlook exists


def test_forecast_clamps_below_min():
    fc = ext.get_weather_forecast(days=0)
    assert len(fc["daily"]) == 1


def test_forecast_keeps_humidity_high():
    # Scenario design: forecast keeps humidity high so disease pressure keeps
    # rising — that forward-looking signal is the point of this tool.
    fc = ext.get_weather_forecast(days=7)
    assert all(day["humidity_pct"] > 80 for day in fc["daily"])


def test_forecast_days_have_expected_keys():
    day = ext.get_weather_forecast(days=1)["daily"][0]
    assert {"day", "temp_c", "humidity_pct", "rainfall_mm", "condition"} <= day.keys()


def test_literature_search_returns_results():
    res = ext.literature_search("tomato yellow spots")
    assert isinstance(res["results"], list)
    assert len(res["results"]) >= 1
    assert res["query"] == "tomato yellow spots"


def test_forecast_deterministic():
    assert ext.get_weather_forecast(days=5) == ext.get_weather_forecast(days=5)
