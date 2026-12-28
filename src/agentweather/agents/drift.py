"""Drift Agent: are the live data or the forecast errors no longer what the model is used to?

Data drift: the last 7 days against training rows from the same time of year, scored with PSI.
The common limit of 0.2 does not work here: ordinary weeks differ far more than that, and it
flagged AQI in over 90% of them. So each metric's limit is what 95% of past weeks stay under.

Model drift: RMSE of the ledger's forecasts over the last 7 days against the validation RMSE. Only
forecasts of the version in use count, because an older one had a different usual error.

One flagged metric is logged. Model drift, or data drift in several metrics at once, also starts
an extra training run.
"""

import logging
import os

import numpy as np
import pandas as pd
import requests
from scipy.stats import ks_2samp

from ..config import get_settings
from ..features import RAIN_MM
from ..training import metrics
from ..training.data import split, truth

log = logging.getLogger(__name__)

WATCHED = ["aqi", "temperature_c", "precipitation_mm", "humidity_pct", "uv_index", "wind_speed_ms",
           "wind_u", "wind_v"]
SEASON_DAYS = 45
MIN_REFERENCE = 500
STARTED = "training started"
COLUMNS = ["time", "metric", "drift_type", "score", "threshold", "drifted", "samples", "detail", "action"]


def psi(reference, live, bins=10):
    """Population Stability Index over the deciles of the reference. 0 means the same distribution."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))[1:-1]
    if len(edges) == 0:  # nearly all values are the same, like rain in the dry season: that value or more
        edges = np.array([np.nextafter(np.min(reference), np.inf)])
    def shares(values):
        counts = np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)
        return np.clip(counts / len(values), 1e-3, None)
    a, b = shares(reference), shares(live)
    return float(((b - a) * np.log(b / a)).sum())


def _same_season(table, day):
    apart = np.abs(table.index.dayofyear - day.dayofyear)
    return table[np.minimum(apart, 366 - apart) <= SEASON_DAYS]


def usual_psi(train, window):
    """For each metric, the PSI that 95% of past weeks stay under, each against the rest of its season."""
    scores = []
    for end in pd.date_range(train.index[0] + window, train.index[-1], freq="7D"):
        week = train.loc[end - window:end]
        others = train[(train.index < end - pd.Timedelta(days=30)) | (train.index > end + pd.Timedelta(days=30))]
        reference = _same_season(others, end)
        if len(reference) >= MIN_REFERENCE and len(week) > 24:
            scores.append([psi(reference[m].to_numpy(), week[m].to_numpy()) for m in WATCHED])
    if not scores:
        return dict.fromkeys(WATCHED, 0.0)
    return dict(zip(WATCHED, np.quantile(scores, 0.95, axis=0)))


def data_drift(features, train, settings):
    window = pd.Timedelta(days=settings["window_days"])
    live = features[features.index > features.index[-1] - window]
    reference = _same_season(train, features.index[-1])
    if len(reference) < MIN_REFERENCE:
        reference = train
    usual = usual_psi(train, window)
    rows = []
    for metric in WATCHED:
        score = psi(reference[metric].to_numpy(), live[metric].to_numpy())
        limit = max(settings["psi_threshold"], float(usual[metric]))
        p_value = ks_2samp(reference[metric], live[metric]).pvalue
        rows.append({"metric": metric, "drift_type": "data", "score": score, "threshold": limit,
                     "drifted": score > limit, "samples": len(live),
                     "detail": f"mean {live[metric].mean():.2f} live, {reference[metric].mean():.2f} in training "
                               f"(same season), KS p={p_value:.2g}"})
    return rows


def _errors(ledger, features):
    """Forecast minus real value for every ledger row whose hour has passed."""
    real = features.assign(rain_probability=(features["precipitation_mm"] > RAIN_MM).astype(float))
    names = list(ledger["metric"].unique())
    long = real[names].rename_axis("time").reset_index().melt("time", var_name="metric", value_name="real")
    done = ledger.assign(time=pd.to_datetime(ledger["time"], utc=True)).merge(long, on=["time", "metric"])
    done["error"] = done["forecast"] - done["real"]
    turn = done["metric"] == "wind_direction_deg"
    done.loc[turn, "error"] = metrics.angle_error(done.loc[turn, "forecast"], done.loc[turn, "real"])
    return done.dropna(subset=["error"])


def model_drift(ledger, features, forecaster, validation, settings, version=None):
    if ledger is not None and version is not None:
        ledger = ledger[ledger["model_version"] == version]
    if ledger is None or ledger.empty:
        return []
    done = _errors(ledger, features)
    done = done[done["time"] > features.index[-1] - pd.Timedelta(days=settings["window_days"])]
    usual = metrics.score(truth(validation), forecaster.predict(validation, past=features))["rmse"]
    rows = []
    for metric, part in done.groupby("metric"):
        recent = float(np.sqrt((part["error"] ** 2).mean()))
        enough = len(part) >= settings["min_forecasts"]
        ratio = recent / usual[metric]
        rows.append({"metric": metric, "drift_type": "model", "score": ratio,
                     "threshold": settings["model_error_ratio"],
                     "drifted": bool(enough and ratio > settings["model_error_ratio"]), "samples": len(part),
                     "detail": f"RMSE {recent:.3g} recently, {usual[metric]:.3g} on validation"
                               + ("" if enough else ", too few forecasts to judge")})
    return rows


def start_training(reason):
    """Ask GitHub to start the training workflow. False if that is not possible from here."""
    token, repository = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if not token or not repository:
        log.warning("drift agent: not running on GitHub, so no training was started")
        return False
    try:
        reply = requests.post(
            f"https://api.github.com/repos/{repository}/actions/workflows/train.yml/dispatches",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            json={"ref": "main", "inputs": {"reason": reason}}, timeout=30)
    except requests.RequestException as exc:
        log.warning("drift agent: could not start training (%s)", type(exc).__name__)
        return False
    if not reply.ok:
        log.warning("drift agent: could not start training (HTTP %d)", reply.status_code)
    return reply.ok


def _within(past, now, hours):
    return past[pd.to_datetime(past["time"], utc=True) > now - pd.Timedelta(hours=hours)]


def run(state, start=start_training):
    now = state.get("now") or pd.Timestamp.now(tz="UTC").floor("s")
    settings = get_settings().section("drift")
    past = state.get("drift_log")
    if past is None:
        past = pd.DataFrame(columns=COLUMNS)
    if len(_within(past, now, settings["check_every_hours"])):
        log.info("drift agent: checked less than %d hours ago", settings["check_every_hours"])
        return {"drift": pd.DataFrame(columns=COLUMNS)}

    train, validation, _ = split(state["features"])
    data = data_drift(state["features"], train, settings)
    model = model_drift(state.get("ledger"), state["features"], state["forecaster"], validation, settings,
                        state.get("model_version"))
    data_hits = [r["metric"] for r in data if r["drifted"]]
    model_hits = [r["metric"] for r in model if r["drifted"]]

    action = "logged only"
    if model_hits or len(data_hits) >= settings["retrain_min_metrics"]:
        recent = _within(past, now, settings["retrain_cooldown_hours"])
        if (recent["action"] == STARTED).any():
            action = "training already started in the last day"
        else:
            reason = f"drift: model {', '.join(model_hits) or 'none'}; data {', '.join(data_hits) or 'none'}"
            action = STARTED if start(reason) else "training could not be started"

    table = pd.DataFrame(data + model)
    table["time"], table["action"] = now, np.where(table["drifted"], action, "none")
    for row in table[table["drifted"]].itertuples():
        # GitHub shows ::warning:: lines at the top of the run, which is how the team is told
        print(f"::warning title=Drift in {row.metric}::{row.drift_type} drift, score {row.score:.2f} "
              f"(limit {row.threshold:.2f}). {row.detail}. Action: {row.action}")
    log.info("drift agent: %d of %d checks drifted", int(table["drifted"].sum()), len(table))
    return {"drift": table[COLUMNS]}
