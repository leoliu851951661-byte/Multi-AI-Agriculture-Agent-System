"""Unit tests for the shared MCP call logger (provenance trail, seam #7)."""
import json

import local_farm_sensors as local
import external_services as ext


def test_log_call_returns_result_unchanged():
    import _log
    result = {"x": 1}
    assert _log.log_call("s", "t", {"a": 1}, result) is result


def test_tool_call_appends_log_line(tmp_log_dir):
    local.get_soil_ph(field="block-A")
    log_file = tmp_log_dir / "mcp_local_farm_sensors.jsonl"
    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    rec = json.loads(lines[-1])
    assert rec["server"] == "local_farm_sensors"
    assert rec["tool"] == "get_soil_ph"
    assert rec["args"] == {"field": "block-A"}
    assert rec["result"]["ph"] == 6.3
    assert "ts" in rec


def test_each_server_logs_to_its_own_file(tmp_log_dir):
    local.get_humidity()
    ext.literature_search("q")
    assert (tmp_log_dir / "mcp_local_farm_sensors.jsonl").exists()
    assert (tmp_log_dir / "mcp_external_services.jsonl").exists()


def test_log_line_is_valid_json(tmp_log_dir):
    ext.get_weather_forecast(days=2)
    log_file = tmp_log_dir / "mcp_external_services.jsonl"
    for line in log_file.read_text(encoding="utf-8").strip().splitlines():
        json.loads(line)  # raises if any line is malformed
