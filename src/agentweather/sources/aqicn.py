"""AQICN: AQI reported by the nearest ground station."""

from datetime import datetime, timezone
from math import asin, cos, radians, sin, sqrt

from .http import SourceError, get_json

FEED_URL = "https://api.waqi.info/feed/{station}/"


def _distance_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    a = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371 * asin(sqrt(a))


def fetch_station_aqi(station, lat, lon, token, max_age_hours=6, now=None):
    """Latest station reading.

    Dead stations keep returning their last value with status "ok" (Lahore US Embassy
    stopped in Feb 2025), so anything older than max_age_hours is rejected.
    """
    payload = get_json(FEED_URL.format(station=station), {"token": token})
    if payload.get("status") != "ok":
        raise SourceError("AQICN request was rejected")
    data = payload["data"]
    try:
        aqi = float(data["aqi"])
    except (TypeError, ValueError):
        raise SourceError("AQICN station has no current AQI") from None

    measured = datetime.fromisoformat(data["time"]["iso"]).astimezone(timezone.utc)
    age = ((now or datetime.now(timezone.utc)) - measured).total_seconds() / 3600
    if age > max_age_hours:
        raise SourceError(f"AQICN station is stale, last reading {measured:%Y-%m-%d %H:%M} UTC")

    return {
        "time": measured,
        "aqicn_aqi": aqi,
        "station": data["city"]["name"],
        "distance_km": round(_distance_km(lat, lon, *data["city"]["geo"]), 1),
    }
