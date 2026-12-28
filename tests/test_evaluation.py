import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate_agents as ev  # noqa: E402

DAYS = pd.date_range("2026-12-01", periods=3, freq="D", tz="UTC")


def table(aqi_per_day):
    hours = pd.date_range(DAYS[0], periods=24 * len(aqi_per_day), freq="h")
    return pd.DataFrame({"time": hours, "metric": "aqi", "forecast": [v for v in aqi_per_day for _ in range(24)]})


def test_measured_fog_needs_more_humidity_than_a_forecast():
    humid = table([94]).assign(metric="humidity_pct")
    assert ev.levels(humid) == {"fog_risk": 1} and ev.levels(humid, real=True) == {}


def test_alert_days_are_counted_as_caught_missed_and_false():
    compared = ev.compare_days(table([320, 160, 50]), table([250, 50, 160]), DAYS)
    air = ev.summary(compared[compared["hazard"] == "air_quality"])
    assert (air["caught"], air["false alarms"], air["missed"], air["too high"]) == (1, 1, 1, 1)
