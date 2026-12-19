from datetime import datetime, timezone

import pytest

import pandas as pd

from agentweather.sources import aqicn, http, openweather
from agentweather.sources.http import SourceError

NOW = datetime(2026, 12, 15, 12, tzinfo=timezone.utc)


def feed(iso, aqi=161):
    return {"status": "ok", "data": {"aqi": aqi, "time": {"iso": iso},
                                     "city": {"name": "X", "geo": [31.62, 74.87]}}}


def test_fresh_station_is_accepted(monkeypatch):
    monkeypatch.setattr(aqicn, "get_json", lambda *a, **k: feed("2026-12-15T16:00:00+05:00"))
    reading = aqicn.fetch_station_aqi("x", 31.52, 74.36, "t", now=NOW)
    assert reading["aqicn_aqi"] == 161
    assert 45 < reading["distance_km"] < 55


@pytest.mark.parametrize("payload", [feed("2025-02-18T18:00:00+05:00"),
                                     feed("2026-12-15T16:00:00+05:00", aqi="-")])
def test_stale_or_empty_station_is_rejected(monkeypatch, payload):
    monkeypatch.setattr(aqicn, "get_json", lambda *a, **k: payload)
    with pytest.raises(SourceError):
        aqicn.fetch_station_aqi("x", 31.52, 74.36, "t", now=NOW)


def test_errors_do_not_leak_the_key(monkeypatch):
    class Response:
        ok, status_code = False, 401

    monkeypatch.setattr(http.requests, "get", lambda *a, **k: Response())
    with pytest.raises(SourceError) as err:
        http.get_json("https://example.com", {"appid": "secret123"})
    assert "secret123" not in str(err.value) and "401" in str(err.value)


def test_air_pollution_is_fetched_in_pieces(monkeypatch):
    calls = []

    def fake(url, params, timeout):
        calls.append((params["start"], params["end"]))
        hours = range(params["start"], params["end"] + 1, 3600)
        return {"list": [{"dt": h, "components": dict.fromkeys(openweather.POLLUTANTS, 1.0)} for h in hours]}

    monkeypatch.setattr(openweather, "get_json", fake)
    start = pd.Timestamp("2026-01-01", tz="UTC")
    df = openweather.fetch_air_pollution(1, 2, start, start + pd.Timedelta(days=5), "k")
    assert len(calls) == 3
    assert len(df) == 5 * 24 + 1 and df.index.is_unique and df.index.is_monotonic_increasing
