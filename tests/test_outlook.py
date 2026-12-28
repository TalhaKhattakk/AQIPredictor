import joblib
import numpy as np
import pandas as pd
import pytest

from agentweather import outlook, pipeline
from agentweather.features import feature_columns
from agentweather.sources.http import SourceError
from agentweather.training import models
from agentweather.training.data import OUTPUTS

RAW = ["temperature_c", "humidity_pct", "precipitation_mm", "wind_speed_ms", "wind_direction_deg",
       "pressure_hpa", "cloud_cover_pct"]


def hours(n, start="2026-01-01"):
    return pd.date_range(start, periods=n, freq="h", tz="UTC", name="time")


def features(n=72):
    df = pd.DataFrame({c: 1.0 for c in outlook.WEATHER}, index=hours(n))
    df["temperature_c"] = np.arange(n, dtype=float)
    return df


def forecasts(n):
    df = pd.DataFrame({c: 2.0 for c in RAW}, index=hours(n))
    df["temperature_c"] = 1000.0 + np.arange(n)
    df["wind_direction_deg"] = 270.0
    return df


def test_each_row_gets_the_forecast_for_24_hours_later():
    out = outlook.add(features(), forecasts(96))
    assert (out["next_temperature_c"] == 1024.0 + np.arange(72)).all()
    # average of the 24 hours that end at the forecast hour
    assert out["nextday_temperature_c"].iloc[30] == pytest.approx(1000 + np.arange(31, 55).mean())
    assert out["next_wind_u"].iloc[0] == pytest.approx(2.0)  # wind from the west blows to the east
    assert out["next_wind_v"].iloc[0] == pytest.approx(0.0)


def test_missing_outlook_means_same_as_today():
    df = features()
    for table in (None, forecasts(96).iloc[:0]):
        assert (outlook.add(df, table)["next_temperature_c"] == df["temperature_c"]).all()
    late = outlook.add(df, forecasts(80))  # nothing about the last 16 hours yet
    assert late["next_temperature_c"].iloc[55] == 1079.0
    assert late["next_temperature_c"].iloc[-1] == df["temperature_c"].iloc[-1]
    assert late[outlook.COLUMNS].notna().all(axis=None)


def test_real_weather_after_the_forecast_was_made_is_never_used():
    a, b = features(), features()
    b.iloc[50:] = 99.0
    known = outlook.add(a, forecasts(60)).iloc[:50]
    pd.testing.assert_frame_equal(known, outlook.add(b, forecasts(60)).iloc[:50])


def test_every_output_uses_the_outlook(table):
    df = outlook.add(table, None)
    assert not set(outlook.COLUMNS) & set(feature_columns(df))
    model = models.ForestModel(trees=5).fit(df)
    assert all(set(outlook.COLUMNS) <= set(model.inputs(name)) for name in OUTPUTS)
    assert not set(outlook.COLUMNS) & set(models.ForestModel(trees=5).fit(table).inputs("aqi"))  # none in the table


def test_models_saved_without_an_outlook_still_work(table, tmp_path):
    joblib.dump(models.RidgeModel().fit(table), tmp_path / "old.joblib")
    old = joblib.load(tmp_path / "old.joblib")
    del old.with_outlook  # as in the first registered version
    assert old.predict(outlook.add(table, None)).notna().all(axis=None)


def test_outlook_can_be_unavailable(monkeypatch):
    def down(*args):
        raise SourceError("down")
    monkeypatch.setattr(pipeline.openmeteo, "fetch_day_ahead", down)
    assert pipeline.fetch_outlook(*hours(5)[[0, -1]]) is None


def test_outlook_reaches_24_hours_ahead(monkeypatch):
    monkeypatch.setattr(pipeline.openmeteo, "fetch_day_ahead", lambda *args: forecasts(240))
    got = pipeline.fetch_outlook(*hours(10)[[0, -1]])
    assert got.index[0] == hours(1)[0] and got.index[-1] == hours(34)[-1]
