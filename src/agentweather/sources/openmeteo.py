"""Open-Meteo: weather, UV and backup pollutant data. No API key needed."""

from datetime import date, timedelta

import pandas as pd

from .http import get_json

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# Past runs of the same models as the forecast API, so history matches live data.
HISTORY_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
# The forecast for each hour as it was made one day earlier.
DAY_AHEAD_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER = {
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "humidity_pct",
    "precipitation": "precipitation_mm",
    "wind_speed_10m": "wind_speed_ms",
    "wind_direction_10m": "wind_direction_deg",
    "surface_pressure": "pressure_hpa",
    "cloud_cover": "cloud_cover_pct",
    "uv_index": "uv_index",
}
AIR = {
    "pm2_5": "pm2_5",
    "pm10": "pm10",
    "ozone": "o3",
    "nitrogen_dioxide": "no2",
    "sulphur_dioxide": "so2",
    "carbon_monoxide": "co",
}


def _hourly(url, lat, lon, start, end, columns, **extra):
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(columns),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": "UTC",
        **extra,
    }
    # long ranges can take a while, and the history API sometimes stalls for a minute
    hourly = get_json(url, params, timeout=60, retries=5)["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time").rename(columns=columns).astype(float)


def fetch_weather(lat, lon, start: date, end: date):
    recent = start >= date.today() - timedelta(days=60)
    url = FORECAST_URL if recent else HISTORY_URL
    return _hourly(url, lat, lon, start, end, WEATHER, wind_speed_unit="ms")


def fetch_day_ahead(lat, lon, start: date, end: date):
    """Weather for each hour as forecast 24 hours before it. `end` can be tomorrow."""
    columns = {f"{name}_previous_day1": ours for name, ours in WEATHER.items() if name != "uv_index"}
    return _hourly(DAY_AHEAD_URL, lat, lon, start, end, columns, wind_speed_unit="ms")


def fetch_air_quality(lat, lon, start: date, end: date):
    return _hourly(AIR_QUALITY_URL, lat, lon, start, end, AIR)
