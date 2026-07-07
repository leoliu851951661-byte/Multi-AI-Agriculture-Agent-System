"""Unit tests for MCP Server 1 — local farm sensors."""
import asyncio

import local_farm_sensors as local

EXPECTED_TOOLS = {
    "get_temperature", "get_humidity", "get_rainfall",
    "get_soil_ph", "get_soil_nutrients", "get_soil_organic_matter",
    "get_soil_moisture", "get_irrigation_schedule", "get_water_quality",
    "get_drainage_status", "get_crop_stage", "get_leaf_symptoms",
    "get_pest_status",
}


def test_all_tools_registered():
    tools = asyncio.run(local.mcp.list_tools())
    names = {t.name for t in tools}
    assert names == EXPECTED_TOOLS


def test_soil_ph_matches_scenario():
    assert local.get_soil_ph()["ph"] == 6.3


def test_humidity_high_scenario():
    # Scenario: humidity has stayed above 85% -> disease pressure.
    assert local.get_humidity()["humidity_pct"] > 85


def test_temperature_in_scenario_band():
    # Scenario says 24-28 C.
    assert 24 <= local.get_temperature()["temp_c"] <= 28


def test_leaf_symptoms_match_report():
    symptoms = local.get_leaf_symptoms()["symptoms"]
    assert "yellow spots on leaves" in symptoms
    assert "leaf curling" in symptoms


def test_default_field_applied():
    assert local.get_soil_ph()["field"] == "greenhouse-1"


def test_custom_field_echoed():
    assert local.get_soil_moisture(field="block-B")["field"] == "block-B"


def test_shared_rainfall_single_source():
    # get_rainfall is the one tool shared by Climate + Irrigation: two reads
    # must be identical (single source of truth, no duplication/drift).
    a = local.get_rainfall()
    b = local.get_rainfall()
    assert a == b


def test_shared_soil_moisture_single_source():
    a = local.get_soil_moisture()
    b = local.get_soil_moisture()
    assert a == b


def test_soil_nutrients_shape():
    n = local.get_soil_nutrients()
    assert {"n", "p", "k"} <= n.keys()


def test_reads_are_deterministic():
    # Reproducibility: canned reads never vary between calls.
    assert local.get_temperature() == local.get_temperature()
    assert local.get_pest_status() == local.get_pest_status()
