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


def required_sources():
    """A run stops if one of these is missing."""
    return {get_settings().raw["pollution_source"], "openmeteo_weather"}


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
    if not key:
        log.warning("OPENWEATHER_API_KEY is not set, skipping OpenWeather")
    if key and "openweather_air" in required_sources():
        raw["openweather_air"] = _try(
            "OpenWeather air", openweather.fetch_air_pollution, *where, start, end, key)
    if key and live:
        raw["openweather_weather"] = _try(
            "OpenWeather weather", openweather.fetch_current_weather, *where, key)
    # Open-Meteo also returns hours that have not happened yet
    return {name: df.loc[start:end] for name, df in raw.items() if df is not None}


def fetch_outlook(start, end):
    """Day-ahead weather forecasts for start until 24 hours after end, or None if unavailable."""
    city = get_settings().city
    last = end + pd.Timedelta(hours=get_settings().section("forecast")["horizon_hours"])
    df = _try("Open-Meteo day-ahead forecast", openmeteo.fetch_day_ahead,
              city.latitude, city.longitude, start.date(), last.date())
    return None if df is None else df.loc[start:last].dropna()


def build_features(raw, start, end):
    settings = get_settings()
    # Swapping in another source here would save wrong AQI values, so stop instead. The next
    # hourly run fetches the last few days again and fills the hole.
    missing = required_sources() - set(raw)
    if missing:
        raise SourceError(f"no data from {', '.join(sorted(missing))}, nothing saved")
    # Open-Meteo leads for weather because OpenWeather has no free weather history, and
    # training and live data should come from the same place.
    order = [settings.raw["pollution_source"], "openmeteo_weather", "openweather_weather"]
    frames = [raw[name] for name in order if name in raw]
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
