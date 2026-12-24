"""Forecast Agent: the next 24 hours for every metric, written to the Forecast Ledger.

Each of the newest 24 feature rows has no target yet, and each gives the forecast for the
same hour one day later. Together they cover the next 24 hours.

A forecast is never changed once it is in the ledger. Otherwise a later run, which knows more,
would make past forecasts look better than they were.
"""

import json
import logging

import pandas as pd

from ..explain import contributions
from ..features import wind_direction

log = logging.getLogger(__name__)

HORIZON = pd.Timedelta(hours=24)
DRIVERS = 3
COLUMNS = ["time", "metric", "forecast", "value_now", "model", "model_version", "made_at", "drivers"]


def _drivers(forecaster, metric, rows, past):
    """The inputs with the largest SHAP effect on each forecast, as JSON."""
    effects = contributions(forecaster, metric, rows, past)
    texts = []
    for _, row in effects.iterrows():
        top = row[row.abs().sort_values(ascending=False).index[:DRIVERS]]
        texts.append(json.dumps([[name, round(float(value), 3)] for name, value in top.items()]))
    return texts


def make_forecast(features, forecaster, version, made_at):
    """Long table: one row per hour and metric for the 24 hours after the newest feature row."""
    rows = features.loc[features.index > features.index[-1] - HORIZON]
    predicted = forecaster.predict(rows, past=features)
    predicted["wind_direction_deg"] = wind_direction(predicted["wind_u"], predicted["wind_v"])
    now = rows.assign(rain_probability=float("nan"))
    parts = []
    for metric, model in forecaster.choice.items():
        parts.append(pd.DataFrame({
            "time": rows.index + HORIZON,
            "metric": metric,
            "forecast": predicted[metric].astype(float).to_numpy(),
            "value_now": now[metric].astype(float).to_numpy(),
            "model": model,
            "model_version": int(version),
            "made_at": made_at,
            "drivers": _drivers(forecaster, metric, rows, features),
        }))
    return pd.concat(parts, ignore_index=True)[COLUMNS]


def not_in_ledger(forecast, ledger):
    if ledger is None or ledger.empty:
        return forecast
    known = pd.MultiIndex.from_arrays([pd.to_datetime(ledger["time"], utc=True), ledger["metric"]])
    asked = pd.MultiIndex.from_arrays([forecast["time"], forecast["metric"]])
    return forecast[~asked.isin(known)].reset_index(drop=True)


def run(state):
    made_at = pd.Timestamp.now(tz="UTC").floor("s")
    fresh = make_forecast(state["features"], state["forecaster"], state["model_version"], made_at)
    new_rows = not_in_ledger(fresh, state.get("ledger"))
    log.info("forecast agent: %d new forecasts up to %s", len(new_rows), fresh["time"].max())

    # show what was promised first, so the dashboard, alerts and ledger always agree
    forecast = fresh
    if state.get("ledger") is not None and len(new_rows) < len(fresh):
        old = state["ledger"]
        old = old[pd.to_datetime(old["time"], utc=True) >= fresh["time"].min()]
        forecast = pd.concat([old[COLUMNS], new_rows], ignore_index=True)
    return {"forecast": forecast.sort_values(["metric", "time"], ignore_index=True), "new_rows": new_rows}
