import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from agentweather import store  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")
METRICS = ["aqi", "temperature_c", "precipitation_mm", "rain_probability", "humidity_pct",
           "uv_index", "wind_speed_ms", "wind_direction_deg"]
NOW = pd.Timestamp.now("UTC").floor("h")


def tables():
    past = pd.date_range(NOW - pd.Timedelta(hours=30), NOW, freq="h", name="time")
    ahead = pd.date_range(NOW + pd.Timedelta(hours=1), periods=24, freq="h")
    call = {"time": NOW, "call_id": "a", "agent": "alert_agent", "model": "m", "attempt": 1,
            "status": "error", "error": "limit reached for org_abc123", "latency_ms": 900}
    return {
        "weather_features": pd.DataFrame({m: np.linspace(1, 90, len(past)) for m in METRICS}, index=past),
        "forecast_ledger": pd.DataFrame([
            {"time": t, "metric": m, "forecast": 0.5, "made_at": NOW} for t in ahead for m in METRICS]).set_index("time"),
        "alerts": pd.DataFrame([{
            "time": NOW, "hazard": "air_quality", "level_name": "Extreme", "ends": ahead[-1], "facts": "facts",
            "public": "Stay inside", "sensitive_groups": "s", "outdoor_workers": "o", "written_by": "m"}]).set_index("time"),
        "weather_reports": pd.DataFrame([{
            "time": NOW, "headline": "Smog tonight", "body": "Text", "written_by": "m"}]).set_index("time"),
        "agent_calls": pd.DataFrame([call]).set_index("time"),
        "agent_failures": pd.DataFrame([{**call, "handled_by": "fixed text"}]).set_index("time"),
        "drift_log": pd.DataFrame([
            {"time": NOW, "metric": "aqi", "drift_type": kind, "score": 3.0, "threshold": 1.5, "drifted": True,
             "detail": "d", "action": "training started"} for kind in ("data", "model")]).set_index("time"),
        "feature_importance": pd.DataFrame([
            {"time": NOW, "metric": m, "model": "ridge", "feature": "pm2_5_lag24", "share": 0.4} for m in METRICS]).set_index("time"),
    }


def open_page(monkeypatch, page, data):
    def load(name, missing_ok=False, since=None, columns=None):
        table = data.get(name)
        return table if table is None or columns is None else table[columns]

    monkeypatch.setattr(store, "load", load)
    app = AppTest.from_file(APP, default_timeout=30)
    app.session_state["section"] = page
    app.run()
    import streamlit as st
    st.cache_data.clear()
    assert not app.exception
    return app


def text(app):
    return json.dumps([str(e.value) for kind in ("markdown", "subheader", "error", "success", "info", "warning", "dataframe")
                       for e in app.get(kind)])


@pytest.mark.parametrize("page, expected", [
    ("Forecast", "Smog tonight"), ("Agent activity", "Failed agent calls"), ("Drift", "training started"),
    ("Explanations", "Ridge"), ("Data analysis", "Two years")])
def test_every_page_shows_its_content(monkeypatch, page, expected):
    app = open_page(monkeypatch, page, tables())
    assert expected in text(app)
    assert "could not be loaded" not in text(app)


@pytest.mark.parametrize("page", ["Forecast", "Agent activity", "Drift", "Explanations"])
def test_pages_work_before_anything_is_saved(monkeypatch, page):
    assert "could not be loaded" not in text(open_page(monkeypatch, page, {}))


def test_account_names_are_removed_from_errors(monkeypatch):
    shown = text(open_page(monkeypatch, "Agent activity", tables()))
    assert "limit reached for org" in shown and "abc123" not in shown
