"""Fetch from every source and build the feature table for a time range."""

import logging

import pandas as pd

from . import features
from .config import get_settings
from .sources import aqicn, openmeteo, openweather
from .sources.http import SourceError

log = logging.getLogger(__name__)


def _try(name, fetch, *args):
    try:
        return fetch(*args)
    except (SourceError, KeyError) as exc:
        log.warning("%s unavailable: %s", name, exc)
        return None


def fetch_sources(start, end, live=True):
    """Raw frames by source name. A source that is down is left out."""
    settings = get_settings()
    city = settings.city
    where = (city.latitude, city.longitude)
    days = (start.date(), end.date())

    raw = {
        "openmeteo_weather": _try("Open-Meteo weather", openmeteo.fetch_weather, *where, *days),
        "openmeteo_air": _try("Open-Meteo air", openmeteo.fetch_air_quality, *where, *days),
    }
    key = settings.secret("OPENWEATHER_API_KEY", required=False)
    if key:
        raw["openweather_air"] = _try(
            "OpenWeather air", openweather.fetch_air_pollution, *where, start, end, key)
        if live:
            raw["openweather_weather"] = _try(
                "OpenWeather weather", openweather.fetch_current_weather, *where, key)
    else:
        log.warning("OPENWEATHER_API_KEY is not set, skipping OpenWeather")
    # Open-Meteo also returns hours that have not happened yet
    return {name: df.loc[start:end] for name, df in raw.items() if df is not None}


# Open-Meteo leads for weather because OpenWeather has no free weather history, and
# training and live data should come from the same place.
PRIORITY = ["openweather_air", "openmeteo_weather", "openweather_weather"]


def build_features(raw, start, end):
    settings = get_settings()
    # The two pollution sources disagree by up to 3x in winter, so Open-Meteo is never used
    # in place of OpenWeather. Without OpenWeather the run stops rather than saving wrong AQI;
    # the next hourly run fetches the last few days again and fills the hole.
    if "openweather_air" not in raw:
        raise SourceError("no OpenWeather pollution data, nothing saved")
    if "openmeteo_weather" not in raw:
        raise SourceError("no Open-Meteo weather data, nothing saved")
    frames = [raw[name] for name in PRIORITY if name in raw]
    horizon = settings.section("forecast")["horizon_hours"]
    return features.build(frames, start, end, settings.city.timezone, horizon)


def raw_table(raw, station=None):
    """All raw readings in one table with a source column."""
    frames = [df.assign(source=name) for name, df in raw.items()]
    if station:
        hour = pd.DatetimeIndex([station["time"]], name="time").floor("h")
        frames.append(pd.DataFrame({"aqicn_aqi": station["aqicn_aqi"], "source": "aqicn"}, index=hour))
    columns = features.BASE + ["aqicn_aqi", "source"]
    return pd.concat(frames).reindex(columns=columns).reset_index()


def fetch_station():
    settings = get_settings()
    token = settings.secret("AQICN_TOKEN", required=False)
    if not token:
        log.warning("AQICN_TOKEN is not set, skipping AQICN")
        return None
    city = settings.city
    return _try("AQICN", aqicn.fetch_station_aqi,
                city.aqicn_station, city.latitude, city.longitude, token)
