import numpy as np
import pandas as pd
import pytest

from agentweather import features, pipeline


def frames(hours=96):
    idx = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC", name="time")
    weather = pd.DataFrame(1.0, index=idx, columns=features.WEATHER)
    high = pd.DataFrame(300.0, index=idx, columns=features.POLLUTANTS)
    low = pd.DataFrame(100.0, index=idx, columns=features.POLLUTANTS)
    return idx, {"openmeteo_weather": weather, "openweather_air": high, "openmeteo_air": low}


def use_source(monkeypatch, name):
    monkeypatch.setitem(pipeline.get_settings().raw, "pollution_source", name)


@pytest.mark.parametrize("source, value", [("openmeteo_air", 100), ("openweather_air", 300)])
def test_pollution_sources_are_not_mixed(monkeypatch, source, value):
    use_source(monkeypatch, source)
    idx, raw = frames()
    raw[source] = raw[source].copy()
    raw[source].iloc[50:60] = np.nan
    df = pipeline.build_features(raw, idx[0], idx[-1])
    assert (df["pm2_5"] == value).all()
    assert df["imputed_pm2_5"].sum() == 10


@pytest.mark.parametrize("source", ["openmeteo_air", "openweather_air"])
def test_stops_when_the_pollution_source_is_down(monkeypatch, source):
    use_source(monkeypatch, source)
    idx, raw = frames()
    del raw[source]
    with pytest.raises(pipeline.SourceError):
        pipeline.build_features(raw, idx[0], idx[-1])
