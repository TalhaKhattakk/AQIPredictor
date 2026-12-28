import numpy as np
import pandas as pd
import pytest

pytest.importorskip("langgraph")
pytest.importorskip("shap")

from agentweather import features
from agentweather.agents import alert, drift, graph, llm
from agentweather.training import models
from agentweather.training.forecaster import Forecaster

METRICS = ["aqi", "temperature_c", "precipitation_mm", "rain_probability", "humidity_pct",
           "uv_index", "wind_speed_ms", "wind_direction_deg"]
SETTINGS = {"window_days": 7, "psi_threshold": 0.2, "model_error_ratio": 1.5, "min_forecasts": 48}


@pytest.fixture(scope="module")
def table():
    idx = pd.date_range("2026-01-01", periods=24 * 90, freq="h", tz="UTC", name="time")
    rng = np.random.default_rng(1)
    raw = pd.DataFrame(rng.uniform(1, 50, (len(idx), len(features.BASE))), index=idx, columns=features.BASE)
    raw["wind_direction_deg"] = rng.uniform(0, 360, len(idx))
    raw["precipitation_mm"] = np.where(rng.random(len(idx)) < 0.2, 1.0, 0.0)
    return features.build([raw], idx[0], idx[-1], "Asia/Karachi")


@pytest.fixture(scope="module")
def forecaster(table):
    return Forecaster(dict.fromkeys(METRICS, "ridge"), {"ridge": models.RidgeModel().fit(table.iloc[:1400])})


@pytest.fixture
def state(table, forecaster):
    return {"features": table, "forecaster": forecaster, "ledger": None, "drift_log": None, "now": table.index[-1]}


def ledger(table, wrong_by, rows=100):
    recent = table.iloc[-rows:]
    return pd.DataFrame({"time": recent.index, "metric": "temperature_c",
                         "forecast": (recent["temperature_c"] + wrong_by).to_numpy()})


def shifted(table, metrics):
    moved = table.copy()
    moved.loc[moved.index[-7 * 24:], metrics] += 100
    return moved


def test_psi_is_zero_for_the_same_data_and_large_for_a_shift():
    values = np.random.default_rng(0).normal(size=5000)
    assert drift.psi(values, values) == pytest.approx(0)
    assert drift.psi(values, values + 2) > 1
    assert drift.psi(np.zeros(1000), np.zeros(100)) == pytest.approx(0)  # UV at night, dry weeks


def test_only_the_shifted_metric_is_flagged(table):
    rows = drift.data_drift(shifted(table, ["aqi"]), table.iloc[:1400], SETTINGS)
    assert [r["metric"] for r in rows if r["drifted"]] == ["aqi"]


def test_model_drift_compares_recent_errors_with_validation(table, forecaster):
    validation = table.iloc[1450:1700]
    def check(wrong_by, rows=100):
        [row] = drift.model_drift(ledger(table, wrong_by, rows), table, forecaster, validation, SETTINGS)
        return row
    assert not check(1)["drifted"]
    assert check(90)["drifted"]
    few = check(90, rows=20)
    assert not few["drifted"] and "too few" in few["detail"]


def test_model_drift_ignores_forecasts_of_older_versions(table, forecaster):
    made = pd.concat([ledger(table, 90).assign(model_version=1), ledger(table, 1, 60).assign(model_version=2)])
    def check(version):
        return drift.model_drift(made, table, forecaster, table.iloc[1450:1700], SETTINGS, version)
    assert check(1)[0]["drifted"]
    assert not check(2)[0]["drifted"] and check(2)[0]["samples"] == 60
    assert check(3) == []


def test_wind_direction_errors_go_the_short_way_round(table):
    times = table.index[-3:]
    made = pd.DataFrame({"time": times, "metric": "wind_direction_deg",
                         "forecast": (table.loc[times, "wind_direction_deg"] + 350).to_numpy() % 360})
    assert drift._errors(made, table)["error"].to_numpy() == pytest.approx(10)


def test_training_starts_once_and_then_waits(state, table):
    reasons = []
    def start(reason):
        reasons.append(reason)
        return True
    state["features"] = shifted(table, ["aqi", "temperature_c", "humidity_pct"])
    first = drift.run(state, start=start)["drift"]
    assert set(first.loc[first["drifted"], "action"]) == {drift.STARTED} and "aqi" in reasons[0]

    soon = {**state, "drift_log": first, "now": state["now"] + pd.Timedelta(hours=1)}
    assert drift.run(soon, start=start)["drift"].empty
    later = {**state, "drift_log": first, "now": state["now"] + pd.Timedelta(hours=7)}
    again = drift.run(later, start=start)["drift"]
    assert set(again.loc[again["drifted"], "action"]) == {"training already started in the last day"}
    assert len(reasons) == 1


def test_drift_in_a_single_metric_is_only_logged(state, table):
    state["features"] = shifted(table, ["aqi"])
    result = drift.run(state, start=lambda reason: pytest.fail("must not start training"))["drift"]
    assert result.loc[result["drifted"], "action"].tolist() == ["logged only"]
    assert set(result.loc[~result["drifted"], "action"]) == {"none"}


def test_training_is_not_started_outside_github(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(drift.requests, "post", lambda *a, **k: pytest.fail("must not call GitHub"))
    assert drift.start_training("test") is False


def test_one_broken_agent_does_not_stop_the_others(state, monkeypatch):
    def broken(state):
        raise RuntimeError("bug")
    def offline(*args):
        raise ConnectionError("offline")
    monkeypatch.setattr(alert, "run", broken)
    monkeypatch.setattr(llm, "_groq", offline)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: None)
    result = graph.build().invoke({**state, "model_version": 1})
    assert len(result["new_rows"]) == 24 * len(METRICS)
    assert len(result["new_report"]) == 1 and len(result["drift"]) == len(drift.WATCHED)
    [crash] = [c for c in result["calls"] if c["status"] == "crash"]
    assert crash["agent"] == "alert_agent" and "bug" in crash["error"]
    failed = llm.failures(result["calls"])
    assert failed.set_index("agent").loc["alert_agent", "handled_by"] == "skipped"


def test_rain_after_a_dry_reference_counts_as_drift():
    dry = np.where(np.arange(1000) % 50 == 0, 1.0, 0.0)   # 2% wet hours
    wet = np.where(np.arange(168) % 5 == 0, 1.0, 0.0)     # 20%
    assert drift.psi(dry, wet) > 0.2
