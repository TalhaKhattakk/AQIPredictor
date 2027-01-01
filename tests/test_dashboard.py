import json
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from agentweather import store  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parents[1] / "app"))
import latest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")
METRICS = ["aqi", "temperature_c", "precipitation_mm", "rain_probability", "humidity_pct",
           "uv_index", "wind_speed_ms", "wind_direction_deg"]
METRICS_SHOWN = ["aqi", "temperature_c", "rain_probability", "precipitation_mm", "humidity_pct",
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
            {"time": t, "metric": m, "forecast": 0.5, "made_at": NOW, "model_version": 4} for t in past[-3:].append(ahead) for m in METRICS]).set_index("time"),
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


def open_page(monkeypatch, data):
    def load(name, missing_ok=False, since=None, columns=None):
        table = data.get(name)
        return table if table is None or columns is None else table[columns]

    monkeypatch.setattr(store, "load", load)
    monkeypatch.setattr(store, "_project", lambda: None)
    st.cache_resource.clear()
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception and not app.error
    html = app.get("iframe")[0].proto.srcdoc
    start = html.index('type="application/json">') + len('type="application/json">')
    return html, json.loads(html[start:html.index("</script>", start)])


def test_page_gets_every_part(monkeypatch):
    html, data = open_page(monkeypatch, tables())
    assert "/* style.css */" not in html and "/* page.js */" not in html and 'src="lahore.jpg"' not in html
    assert data["report"]["headline"] == "Smog tonight" and data["active"][0]["public"] == "Stay inside"
    assert [m["key"] for m in data["metrics"]] == METRICS_SHOWN
    assert all(len(m["ahead"]) == 24 for m in data["metrics"])
    assert data["metrics"][2]["ahead"][0][1] == 50  # chance of rain in percent
    assert all(len(m["earlier"]) == 3 for m in data["metrics"])
    assert [a["name"] for a in data["agents"]] == ["Forecast Agent", "Alert Agent", "Weather Report Agent", "Drift Agent"]
    assert data["agents"][0]["note"] == "Model version 4 in use" and data["active"][0]["level"] == "Extreme"
    assert len(data["drift"]["events"]) == 2 and data["drift"]["latest"][0]["share"] == 200
    assert data["why"][0]["inputs"] == [["PM2.5, 24 h ago", 40.0]]
    assert all(c["image"].startswith("data:image/png") for part in data["eda"] for c in part["charts"])


def test_accuracy_compares_with_measured_values_and_yesterday(monkeypatch):
    made = tables()
    past = made["weather_features"]
    past["wind_direction_deg"] = 350.0
    ledger = made["forecast_ledger"]
    ledger.loc[ledger["metric"] == "wind_direction_deg", "forecast"] = 10.0
    _, data = open_page(monkeypatch, made)
    parts = {p["key"]: p for p in data["accuracy"]}
    assert "rain_probability" not in parts and parts["aqi"]["hours"] == 3
    assert parts["aqi"]["ours"] == pytest.approx((past["aqi"].iloc[-3:] - 0.5).mean(), abs=0.01)
    assert parts["aqi"]["naive"] == pytest.approx(89 / 30 * 24, abs=0.01)
    assert parts["wind_direction_deg"]["ours"] == 20  # across north, not 340


def test_page_works_before_anything_is_saved(monkeypatch):
    _, data = open_page(monkeypatch, {})
    assert data["now"] is None and data["accuracy"] == [] and data["alerts"] == [] and data["why"] == [] and data["drift"]["last"] is None


def test_account_names_are_removed_from_errors(monkeypatch):
    html, data = open_page(monkeypatch, tables())
    assert data["failures"][0]["error"] == "limit reached for org" and "abc123" not in html


def test_text_from_the_model_cannot_add_html(monkeypatch):
    made = tables()
    made["weather_reports"]["headline"] = "</script><script>alert(1)</script>"
    html, data = open_page(monkeypatch, made)
    assert "<script>alert" not in html and data["report"]["headline"].startswith("</script>")


def test_a_failed_load_shows_a_message(monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError("no connection")

    monkeypatch.setattr(store, "load", broken)
    monkeypatch.setattr(store, "_project", type("P", (), {"cache_clear": lambda self: None, "__call__": lambda self: None})())
    st.cache_resource.clear()
    app = AppTest.from_file(APP, default_timeout=30).run()
    html = app.get("iframe")[0].proto.srcdoc
    assert not app.exception and "The data could not be loaded" in html and "no connection" not in html


def test_visitors_get_the_old_data_while_new_data_is_read(monkeypatch):
    clock, reads, go, done = [1000.0], [], threading.Event(), threading.Event()

    def collect():
        if reads:  # every read after the first is held back until the test lets it go
            go.wait(5)
        reads.append(1)
        return len(reads)

    monkeypatch.setattr(latest.time, "time", lambda: clock[0])
    keeper = latest.Latest(collect)
    assert not keeper.ready() and keeper.get() == 1 and keeper.get() == 1 and len(reads) == 1

    read = keeper._read_in_background
    monkeypatch.setattr(keeper, "_read_in_background", lambda: (read(), done.set()))
    clock[0] += latest.FRESH + 1
    assert keeper.get() == 1 and keeper.get() == 1  # nobody waits, and only one read is started
    go.set()
    assert done.wait(5) and keeper.get() == 2 and len(reads) == 2

    clock[0] += latest.USABLE + 1
    assert not keeper.ready() and keeper.get() == 3  # too old to show


def test_a_failed_background_read_keeps_the_old_data(monkeypatch):
    clock, answers = [1000.0], iter(["old", ConnectionError("down"), "new"])

    def collect():
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(latest.time, "time", lambda: clock[0])
    monkeypatch.setattr(latest.threading, "Thread",
                        lambda target, daemon: type("Now", (), {"start": staticmethod(target)}))
    keeper = latest.Latest(collect)
    assert keeper.get() == "old"
    clock[0] += latest.FRESH + 1
    assert keeper.get() == "old" and keeper.get() == "new"


def test_the_loading_bar_does_not_restyle_the_chart_bars():
    css = (Path(APP).parent / "page" / "style.css").read_text(encoding="utf-8")
    assert ".loading-bar {" in css and "\n.bar " not in css
