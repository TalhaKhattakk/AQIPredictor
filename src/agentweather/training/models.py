"""Naive baseline, Ridge and Random Forest. All models share fit(df) and predict(df, past)."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..features import RAIN_MM, feature_columns
from ..outlook import COLUMNS as OUTLOOK
from .data import OUTPUTS, truth

LIMITS = {"aqi": (0, 500), "precipitation_mm": (0, None), "rain_probability": (0, 1),
          "humidity_pct": (0, 100), "uv_index": (0, None), "wind_speed_ms": (0, None)}


def clip(predicted):
    """Keep forecasts inside what is physically possible."""
    out = predicted.copy()
    for name, (low, high) in LIMITS.items():
        if name in out:
            out[name] = out[name].clip(low, high)
    return out


class Naive:
    """The value 24 hours before the forecast hour, which is the value right now."""

    name = "naive"

    def fit(self, df):
        return self

    def predict(self, df, past=None):
        out = pd.DataFrame(index=df.index)
        for name in OUTPUTS:
            if name == "rain_probability":
                out[name] = (df["precipitation_mm"] > RAIN_MM).astype(float)
            else:
                out[name] = df[name]
        return out


class PerTarget:
    """One scikit-learn model per output, a classifier for the chance of rain.

    Outputs listed in `as_change` are learned as the change from the current value.
    All of them also get the weather outlook, if the table has it.
    """

    as_change = ()
    with_outlook = ()  # models saved before the outlook existed have none

    def _regressor(self):
        raise NotImplementedError

    def _classifier(self):
        raise NotImplementedError

    def inputs(self, name):
        return self.columns + (OUTLOOK if name in self.with_outlook else [])

    def fit(self, df):
        self.columns = feature_columns(df)
        self.with_outlook = tuple(OUTPUTS) if set(OUTLOOK) <= set(df.columns) else ()
        real = truth(df)
        self.models = {}
        for name in OUTPUTS:
            ok = real[name].notna()
            model = self._classifier() if name == "rain_probability" else self._regressor()
            y = real.loc[ok, name]
            if name in self.as_change:
                y = y - df.loc[ok, name]
            self.models[name] = model.fit(df.loc[ok, self.inputs(name)], y)
        return self

    def predict(self, df, past=None):
        out = pd.DataFrame(index=df.index)
        for name, model in self.models.items():
            X = df[self.inputs(name)]
            out[name] = model.predict_proba(X)[:, 1] if name == "rain_probability" else model.predict(X)
            if name in self.as_change:
                out[name] += df[name]
        return clip(out)


class RidgeModel(PerTarget):
    name = "ridge"

    def __init__(self, alpha=100.0):
        self.alpha = alpha

    def _regressor(self):
        return make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))

    def _classifier(self):
        return make_pipeline(StandardScaler(), LogisticRegression(alpha=100, max_iter=2000))


class ForestModel(PerTarget):
    name = "random_forest"
    as_change = ("aqi",)  # a forest cannot go beyond the AQI levels it was trained on

    def __init__(self, trees=100, min_leaf=20, max_features=0.3):
        self.params = dict(n_estimators=trees, min_samples_leaf=min_leaf,
                           max_features=max_features, n_jobs=-2, random_state=42)

    def _regressor(self):
        return RandomForestRegressor(**self.params)

    def _classifier(self):
        return RandomForestClassifier(**self.params)
