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


def test_pollution_sources_are_not_mixed():
    idx, raw = frames()
    raw["openweather_air"] = raw["openweather_air"].copy()
    raw["openweather_air"].iloc[50:60] = np.nan
    df = pipeline.build_features(raw, idx[0], idx[-1])
    assert (df["pm2_5"] == 300).all()
    assert df["imputed_pm2_5"].sum() == 10


def test_stops_when_openweather_is_down():
    idx, raw = frames()
    del raw["openweather_air"]
    with pytest.raises(pipeline.SourceError):
        pipeline.build_features(raw, idx[0], idx[-1])
