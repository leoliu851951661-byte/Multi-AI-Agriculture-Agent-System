"""MCP Server 1 — LOCAL FARM SENSORS.

Data that is physically measured *on the local farm* right now: greenhouse
climate sensors, soil probes, the irrigation system, and crop observation.
Everything here is a real-time / recent on-site reading.

Contrast with external_services.py (Server 2), which serves data allocated by
*others* off-site (weather forecast, literature).

All tools return canned, deterministic data for the tomato-greenhouse scenario
and log every call. No real hardware, no network, no API keys.

Run standalone (stdio):  python mcp_servers/local_farm_sensors.py
"""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from _log import log_call  # when run as a script the package dir is on sys.path

SERVER = "local_farm_sensors"
mcp = FastMCP(SERVER)

# --------------------------------------------------------------------------- #
# SCENARIO DATA (canned) — tomato greenhouse under a suspected disease outbreak.
# Matches the docx case: yellow spots + leaf curl + slow growth, humidity >85%
# for 5 days, temp 24-28 C, soil pH 6.3. Externalize to scenario.yaml later
# (seam #6: this block is scenario data, not engine code).
# --------------------------------------------------------------------------- #
FIELD_DEFAULT = "greenhouse-1"


# ----- Greenhouse climate sensors (current, on-site) ----------------------- #
@mcp.tool()
def get_temperature(location: str = FIELD_DEFAULT) -> dict:
    """Current air temperature from the on-site greenhouse sensor (deg C)."""
    return log_call(SERVER, "get_temperature", {"location": location},
                    {"location": location, "temp_c": 26.0})


@mcp.tool()
def get_humidity(location: str = FIELD_DEFAULT) -> dict:
    """Current relative humidity from the on-site greenhouse sensor (percent)."""
    return log_call(SERVER, "get_humidity", {"location": location},
                    {"location": location, "humidity_pct": 88})


@mcp.tool()
def get_rainfall(location: str = FIELD_DEFAULT) -> dict:
    """Recent measured rainfall from the on-site rain gauge (mm, last N days).

    Shared data source: both the Climate Agent and the Irrigation Agent read
    this same tool — defined once, so the figure can never disagree between them.
    """
    return log_call(SERVER, "get_rainfall", {"location": location},
                    {"location": location, "rainfall_mm": 0.0, "days": 5,
                     "note": "no rain recorded; humidity is internal, not from rainfall"})


# ----- Soil probes --------------------------------------------------------- #
@mcp.tool()
def get_soil_ph(field: str = FIELD_DEFAULT) -> dict:
    """Soil pH from the on-site soil probe."""
    return log_call(SERVER, "get_soil_ph", {"field": field},
                    {"field": field, "ph": 6.3})


@mcp.tool()
def get_soil_nutrients(field: str = FIELD_DEFAULT) -> dict:
    """Soil macronutrients N/P/K from the on-site probe (mg/kg)."""
    return log_call(SERVER, "get_soil_nutrients", {"field": field},
                    {"field": field, "n": 45, "p": 22, "k": 180})


@mcp.tool()
def get_soil_organic_matter(field: str = FIELD_DEFAULT) -> dict:
    """Soil organic matter content (percent)."""
    return log_call(SERVER, "get_soil_organic_matter", {"field": field},
                    {"field": field, "organic_matter_pct": 3.1})


@mcp.tool()
def get_soil_moisture(field: str = FIELD_DEFAULT) -> dict:
    """Soil moisture from the on-site probe (percent).

    Shared data source: read by both the Soil Agent and the Irrigation Agent.
    """
    return log_call(SERVER, "get_soil_moisture", {"field": field},
                    {"field": field, "moisture_pct": 41})


# ----- Irrigation system state --------------------------------------------- #
@mcp.tool()
def get_irrigation_schedule(field: str = FIELD_DEFAULT) -> dict:
    """Current irrigation schedule / last watering from the controller."""
    return log_call(SERVER, "get_irrigation_schedule", {"field": field},
                    {"field": field, "last_watered_hours_ago": 18, "interval_hours": 24})


@mcp.tool()
def get_water_quality(field: str = FIELD_DEFAULT) -> dict:
    """Irrigation water quality from the on-site sensor (EC, salinity)."""
    return log_call(SERVER, "get_water_quality", {"field": field},
                    {"field": field, "ec_ds_m": 1.2, "salinity_ppm": 640})


@mcp.tool()
def get_drainage_status(field: str = FIELD_DEFAULT) -> dict:
    """Drainage / standing-water status from the on-site sensor."""
    return log_call(SERVER, "get_drainage_status", {"field": field},
                    {"field": field, "status": "slow", "note": "trays draining slowly under high humidity"})


# ----- Crop observation ---------------------------------------------------- #
@mcp.tool()
def get_crop_stage(field: str = FIELD_DEFAULT) -> dict:
    """Crop growth stage from on-site observation."""
    return log_call(SERVER, "get_crop_stage", {"field": field},
                    {"field": field, "crop": "tomato", "stage": "early fruiting"})


@mcp.tool()
def get_leaf_symptoms(field: str = FIELD_DEFAULT) -> dict:
    """Observed leaf/plant symptoms from on-site inspection."""
    return log_call(SERVER, "get_leaf_symptoms", {"field": field},
                    {"field": field,
                     "symptoms": ["yellow spots on leaves", "leaf curling", "slower growth"]})


@mcp.tool()
def get_pest_status(field: str = FIELD_DEFAULT) -> dict:
    """Visible pest presence from on-site scouting."""
    return log_call(SERVER, "get_pest_status", {"field": field},
                    {"field": field, "pests_seen": "none confirmed", "traps": "low activity"})


if __name__ == "__main__":
    mcp.run()
