import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("langgraph")
pytest.importorskip("shap")

from agentweather import features
from agentweather.agents import forecast, graph
from agentweather.training import models
from agentweather.training.data import split
from agentweather.training.forecaster import Forecaster

METRICS = ["aqi", "temperature_c", "precipitation_mm", "rain_probability", "humidity_pct",
           "uv_index", "wind_speed_ms", "wind_direction_deg"]


@pytest.fixture(scope="module")
def state():
    idx = pd.date_range("2026-01-01", periods=24 * 40, freq="h", tz="UTC", name="time")
    rng = np.random.default_rng(0)
    raw = pd.DataFrame(rng.uniform(1, 50, (len(idx), len(features.BASE))), index=idx, columns=features.BASE)
    raw["wind_direction_deg"] = rng.uniform(0, 360, len(idx))
    raw["precipitation_mm"] = np.where(rng.random(len(idx)) < 0.2, 1.0, 0.0)
    table = features.build([raw], idx[0], idx[-1], "Asia/Karachi")
    train, _, _ = split(table)
    ridge = models.RidgeModel().fit(train)
    return {"features": table, "forecaster": Forecaster(dict.fromkeys(METRICS, "ridge"), {"ridge": ridge}),
            "model_version": 3, "ledger": None}


def test_forecast_covers_the_next_24_hours_for_every_metric(state):
    result = graph.build().invoke(state)
    table, last = result["forecast"], state["features"].index[-1]
    assert set(table["metric"]) == set(METRICS)
    assert (table.groupby("metric").size() == 24).all()
    assert table["time"].min() == last + pd.Timedelta(hours=1)
    assert table["time"].max() == last + pd.Timedelta(hours=24)
    assert table["forecast"].notna().all()
    assert all(len(json.loads(d)) == forecast.DRIVERS for d in table["drivers"])


def test_forecasts_in_the_ledger_are_never_changed(state):
    first = graph.build().invoke(state)["forecast"]
    ledger = first[first["time"] < first["time"].max()].assign(forecast=-1.0)
    result = graph.build().invoke({**state, "ledger": ledger})
    assert len(result["new_rows"]) == len(METRICS)  # only the newest hour
    assert (result["new_rows"]["time"] == first["time"].max()).all()
    kept = result["forecast"][result["forecast"]["time"] < first["time"].max()]
    assert (kept["forecast"] == -1.0).all()
    assert len(result["forecast"]) == len(first)
