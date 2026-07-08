"""MCP Server 2 — EXTERNAL SERVICES.

Data allocated by *others*, off the local farm: a remote weather service (future
forecast) and an external knowledge base (literature). This is information the
farm does not measure itself — it is fetched from outside providers.

Contrast with local_farm_sensors.py (Server 1), which serves on-site sensor
readings of the here-and-now.

All tools return canned, deterministic data and log every call. No real network.

Run standalone (stdio):  python mcp_servers/external_services.py
"""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from _log import log_call

SERVER = "external_services"
mcp = FastMCP(SERVER)

# --------------------------------------------------------------------------- #
# SCENARIO DATA (canned). The forecast deliberately keeps humidity high for
# several more days, so the Climate Agent can reason that disease pressure will
# *keep rising* — the key forward-looking signal current sensors cannot give.
# --------------------------------------------------------------------------- #
LOCATION_DEFAULT = "greenhouse-1"

# Deterministic 7-day outlook (day 1 = tomorrow).
_FORECAST_7D = [
    {"day": 1, "temp_c": 27, "humidity_pct": 89, "rainfall_mm": 0,  "condition": "humid, overcast"},
    {"day": 2, "temp_c": 27, "humidity_pct": 90, "rainfall_mm": 2,  "condition": "humid, light drizzle"},
    {"day": 3, "temp_c": 26, "humidity_pct": 88, "rainfall_mm": 0,  "condition": "humid, overcast"},
    {"day": 4, "temp_c": 28, "humidity_pct": 86, "rainfall_mm": 0,  "condition": "warm, hazy"},
    {"day": 5, "temp_c": 25, "humidity_pct": 91, "rainfall_mm": 6,  "condition": "humid, rain"},
    {"day": 6, "temp_c": 25, "humidity_pct": 90, "rainfall_mm": 3,  "condition": "humid, showers"},
    {"day": 7, "temp_c": 26, "humidity_pct": 87, "rainfall_mm": 0,  "condition": "humid, overcast"},
]


@mcp.tool()
def get_weather_forecast(location: str = LOCATION_DEFAULT, days: int = 7) -> dict:
    """FUTURE weather outlook from the external weather service (next `days` days).

    Distinct from the on-site sensors: this is prediction, not measurement.
    Lets forward-looking agents reason about *upcoming* humidity/rain (e.g. the
    Climate Agent projecting disease risk, or an Irrigation Agent deciding
    whether to skip watering before expected rain).
    """
    days = max(1, min(days, len(_FORECAST_7D)))
    daily = _FORECAST_7D[:days]
    return log_call(SERVER, "get_weather_forecast", {"location": location, "days": days},
                    {"location": location, "days": days, "daily": daily})


# @mcp.tool()
# def literature_search(query: str) -> dict:
#     """External knowledge-base lookup: returns canned agronomy snippets for a query."""
#     snippets = [
#         "High humidity (>85%) sustained for several days strongly favors fungal "
#         "foliar diseases in tomato, e.g. late blight and leaf mold.",
#         "Yellow leaf spots with curling can indicate fungal infection, but also "
#         "magnesium/nitrogen deficiency or viral disease — confirm before treating.",
#         "Full-greenhouse pesticide spraying without confirmed diagnosis risks "
#         "resistance, crop damage, and residue limits; scout and confirm first.",
#     ]
#     return log_call(SERVER, "literature_search", {"query": query},
#                     {"query": query, "results": snippets})


if __name__ == "__main__":
    mcp.run()
