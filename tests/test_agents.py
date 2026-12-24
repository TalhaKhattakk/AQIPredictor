import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("langgraph")
pytest.importorskip("shap")

from agentweather import features
from agentweather.agents import alert, forecast, graph, llm, rules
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


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    def offline(*args):
        raise ConnectionError("no network in tests")
    monkeypatch.setattr(llm, "_groq", offline)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)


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


NOW = pd.Timestamp("2026-12-24 10:20", tz="UTC")


def hours(metric, values):
    return pd.DataFrame({"time": pd.date_range(NOW.floor("h"), periods=len(values), freq="h"),
                         "metric": metric, "forecast": values})


def good_reply(model, system, user, *rest):
    text = "Hazard ahead. Take care outside."
    return json.dumps({name: dict.fromkeys(rules.AUDIENCES, text) for name in json.loads(user)})


@pytest.mark.parametrize("hazard, value, level", [
    ("air_quality", 100, 0), ("air_quality", 101, 1), ("air_quality", 151, 2), ("air_quality", 201, 3),
    ("air_quality", 301, 4), ("cold", 7, 0), ("cold", 4, 2), ("cold", 1, 3), ("heat", 41, 2), ("uv", 11, 3),
    ("wind", 17.2, 2), ("heavy_rain", 2.4, 0), ("rain_likely", 0.6, 1), ("fog_risk", 96, 1),
    ("dry_air", 10, 1), ("heat", float("nan"), 0)])
def test_rule_levels(hazard, value, level):
    assert rules.BY_HAZARD[hazard].level(value) == level


def test_every_metric_has_a_rule_and_every_rule_has_advice():
    covered = {rule.metric for rule in rules.RULES}
    assert covered == set(METRICS) - {"wind_direction_deg"}  # a direction alone is no hazard
    for rule in rules.RULES:
        for level in range(1, len(rule.limits) + 1):
            hazard = {"hazard": rule.hazard, "level": level, "level_name": rules.LEVELS[level], "peak_value": 1.0,
                      "peak_time": NOW, "starts": NOW, "ends": NOW, "hours": 1, "hours_at_level": 1}
            assert all(rules.fallback_text(hazard, "Asia/Karachi")[who] for who in rules.AUDIENCES)


def test_hazard_facts_use_local_time():
    [hazard] = rules.find_hazards(hours("aqi", [90, 160, 320, 140, 80]))
    assert (hazard["level"], hazard["hours"], hazard["hours_at_level"], hazard["peak_value"]) == (4, 3, 1, 320)
    assert rules.describe(hazard, "Asia/Karachi") == \
        ("Extreme: unhealthy air around Thu 5 PM, peak AQI 320 at Thu 5 PM. "
         "A lower alert level applies to 2 other hours.")


def test_llm_text_is_used_when_it_is_valid():
    result = alert.run({"forecast": hours("aqi", [250]), "now": NOW}, send=good_reply)
    row = result["new_alerts"].iloc[0]
    assert row["written_by"] == "openai/gpt-oss-120b" and row["public"].startswith("Hazard ahead")
    assert [c["status"] for c in result["calls"]] == ["ok"]
    assert llm.failures(result["calls"]).empty


def test_backup_model_is_used_when_the_main_one_fails():
    def send(model, *rest):
        if "120b" in model:
            raise TimeoutError("too slow")
        return good_reply(model, *rest)
    result = alert.run({"forecast": hours("aqi", [250]), "now": NOW}, send=send, pause=0)
    assert result["new_alerts"].iloc[0]["written_by"] == "openai/gpt-oss-20b"
    failed = llm.failures(result["calls"])
    assert len(failed) == 2 and set(failed["handled_by"]) == {"openai/gpt-oss-20b"}


@pytest.mark.parametrize("reply", ["", "sorry", "{}", "[]", '{"air_quality": {"public": "ok"}}'])
def test_alert_still_goes_out_when_every_reply_is_unusable(reply):
    result = alert.run({"forecast": hours("aqi", [250]), "now": NOW}, send=lambda *a: reply, pause=0)
    row = result["new_alerts"].iloc[0]
    assert row["written_by"] == "template" and "AQI 250" in row["public"] and "N95" in row["outdoor_workers"]
    assert {c["status"] for c in result["calls"]} == {"invalid"} and len(result["calls"]) == 4


def test_made_up_numbers_are_rejected():
    facts = {"air_quality": "Severe: unhealthy air around Thu 3 PM, peak AQI 250 at Thu 3 PM."}
    def reply(text):
        return json.dumps({"air_quality": dict.fromkeys(rules.AUDIENCES, text)})
    assert alert.check_reply(reply("AQI 250 at 3 PM. Wear an N95 mask against PM2.5."), facts)
    with pytest.raises(ValueError, match="numbers"):
        alert.check_reply(reply("AQI 180 at 3 PM."), facts)


def test_ongoing_hazard_is_not_repeated_unless_it_gets_worse():
    first = alert.run({"forecast": hours("aqi", [250]), "now": NOW}, send=good_reply)["new_alerts"]
    later = NOW + pd.Timedelta(hours=1)
    def again(value, now):
        table = hours("aqi", [value] * 24)
        return alert.run({"forecast": table, "alert_log": first, "now": now}, send=good_reply)
    assert again(260, later)["new_alerts"].empty and again(260, later)["calls"] == []
    assert len(again(260, later)["hazards"]) == 1  # still known, only not announced again
    assert again(350, later)["new_alerts"].iloc[0]["level"] == 4
    assert len(again(260, NOW + pd.Timedelta(hours=13))["new_alerts"]) == 1
