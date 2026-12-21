"""SARIMAX, one small model per output and hour of the day.

Each hour of the day is its own daily series, so 24 hours ahead is one step ahead. Fitting on
the hourly series instead tunes the model for the next hour, which did worse than the baseline.
"""

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ..features import RAIN_MM
from .data import OUTPUTS
from .models import clip

ORDER = (1, 1, 1)
WEATHER = ["pressure_hpa", "humidity_pct", "wind_speed_ms", "temperature_c", "cloud_cover_pct",
           "wind_u", "wind_v"]
WARM_UP = pd.Timedelta(days=90)
DAY = pd.Timedelta(hours=24)


def _series(df, name):
    return (df["precipitation_mm"] > RAIN_MM).astype(float) if name == "rain_probability" else df[name]


def _inputs(df, y):
    """What is known when the forecast is made, moved to the hour being forecast."""
    X = df[WEATHER].assign(mean24=y.rolling(24, min_periods=1).mean(), change3=y.diff(3).fillna(0))
    return X.set_axis(X.index + DAY)


def _fit_hour(y, X):
    if np.nanstd(y) < 1e-6:  # UV at night is always zero
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(y, exog=X, order=ORDER).fit(disp=0, maxiter=60).params


class SarimaxModel:
    name = "sarimax"

    def __init__(self, outputs=OUTPUTS, jobs=-2):
        self.outputs = list(outputs)
        self.jobs = jobs

    def fit(self, df):
        self.scale, tasks, keys = {}, [], []
        for name in self.outputs:
            y = _series(df, name)
            X = _inputs(df, y)
            X = X[X.index.isin(y.index)]
            self.scale[name] = (X.mean(), X.std().replace(0, 1))
            X = (X - X.mean()) / self.scale[name][1]
            y = y.loc[X.index]
            for hour in range(24):
                at = X.index.hour == hour
                keys.append((name, hour))
                tasks.append(delayed(_fit_hour)(y[at].to_numpy(), X[at].to_numpy()))
        self.params = dict(zip(keys, Parallel(n_jobs=self.jobs)(tasks)))
        return self

    def predict(self, df, past=None):
        """`past` holds earlier rows so the model can catch up with recent days."""
        table = df if past is None else past.loc[df.index[0] - WARM_UP:df.index[-1]]
        out = pd.DataFrame(index=df.index)
        for name in self.outputs:
            y = _series(table, name)
            X = _inputs(table, y)
            mean, std = self.scale[name]
            X = (X - mean) / std
            y = y.reindex(X.index)  # the last day is not known yet
            predicted = pd.Series(np.nan, index=X.index)
            for hour in range(24):
                at = X.index.hour == hour
                if not at.any():
                    continue
                params = self.params[(name, hour)]
                if params is None:
                    predicted[at] = 0.0
                    continue
                model = SARIMAX(y[at].to_numpy(), exog=X[at].to_numpy(), order=ORDER)
                predicted[at] = model.filter(params).predict()  # each value uses only earlier days
            out[name] = predicted.reindex(df.index + DAY).to_numpy()
        return clip(out)
