"""OpenWeather: current weather plus current and past air pollution."""

import pandas as pd

from .http import SourceError, get_json

WEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
AIR_HISTORY_URL = "https://api.openweathermap.org/data/2.5/air_pollution/history"
POLLUTANTS = ["pm2_5", "pm10", "o3", "no2", "so2", "co"]


def fetch_current_weather(lat, lon, api_key):
    """Latest observation as a one-row frame on the hour it belongs to."""
    data = get_json(WEATHER_URL, {"lat": lat, "lon": lon, "units": "metric", "appid": api_key})
    row = {
        "temperature_c": data["main"]["temp"],
        "humidity_pct": data["main"]["humidity"],
        # the rain block is left out of the response when it is dry
        "precipitation_mm": data.get("rain", {}).get("1h", 0.0),
        "wind_speed_ms": data["wind"]["speed"],
        "wind_direction_deg": data["wind"].get("deg"),
        "pressure_hpa": data["main"].get("grnd_level"),
        "cloud_cover_pct": data.get("clouds", {}).get("all"),
    }
    hour = pd.to_datetime(data["dt"], unit="s", utc=True).floor("h")
    return pd.DataFrame(row, index=pd.DatetimeIndex([hour], name="time")).astype(float)


def fetch_air_pollution(lat, lon, start, end, api_key, piece=pd.Timedelta(days=2)):
    """Hourly pollutant concentrations in ug/m3 between two UTC timestamps.

    Asked for in 2-day pieces: longer requests often time out on OpenWeather's side.
    """
    items = []
    piece_start = start
    while piece_start <= end:
        piece_end = min(piece_start + piece, end)
        data = get_json(
            AIR_HISTORY_URL,
            {
                "lat": lat,
                "lon": lon,
                "start": int(piece_start.timestamp()),
                "end": int(piece_end.timestamp()),
                "appid": api_key,
            },
            timeout=60,
        )
        items += data.get("list", [])
        piece_start = piece_end + pd.Timedelta(hours=1)
    if not items:
        raise SourceError("OpenWeather returned no air pollution data")

    df = pd.DataFrame([item["components"] for item in items])[POLLUTANTS]
    df.index = pd.to_datetime([item["dt"] for item in items], unit="s", utc=True).floor("h")
    df.index.name = "time"
    # bad readings come back as negative numbers (-9999)
    df = df.astype(float).where(lambda x: x >= 0)
    return df[~df.index.duplicated(keep="last")].sort_index()
