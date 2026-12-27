"""Which inputs push a forecast up or down, using SHAP on the models that are in use.

Ridge and logistic regression: exact SHAP values for linear models.
Random Forest: TreeExplainer.
LSTM: GradientExplainer (an approximation), added up over the 48 hours it reads.
SARIMAX: SHAP has no explainer for it. Its weather inputs enter linearly, so coefficient times
input is used, and what is left is credited to the metric's own recent days.

Values are in the unit of the metric, except the chance of rain, which is in log-odds.
"""

import numpy as np
import pandas as pd
import shap

from .training.forecaster import columns
from .training.sarimax import DAY, _inputs, _series


def _per_target(model, output, rows):
    X = rows[model.inputs(output)]
    fitted = model.models[output]
    if hasattr(fitted, "steps"):  # scaler + linear model; zero is the training average
        scaled = fitted[0].transform(X)
        values = shap.LinearExplainer(fitted[-1], np.zeros((1, X.shape[1]))).shap_values(scaled)
    else:
        values = shap.TreeExplainer(fitted).shap_values(X, check_additivity=False)
        if np.ndim(values) == 3:  # classifier: keep the "rain" class
            values = values[:, :, 1]
    return pd.DataFrame(values, index=rows.index, columns=X.columns)


def _lstm(model, output, rows, past, background=100, samples=200):
    import torch

    from .training.lstm import INPUTS, REGRESSION

    position = REGRESSION.index(output) if output in REGRESSION else len(REGRESSION)

    class OneOutput(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x)[:, [position]]

    usable = past.index[model._has_history(past, past.index)]
    typical = usable[np.linspace(0, len(usable) - 1, background).astype(int)]
    explainer = shap.GradientExplainer(OneOutput(model.net), model._windows(past, typical))
    values = np.asarray(explainer.shap_values(model._windows(past, rows.index), nsamples=samples, rseed=42))
    values = values.reshape(len(rows), model.window, len(INPUTS)).sum(axis=1)
    if output in REGRESSION:
        values = values * model.y_std[output]
    return pd.DataFrame(values, index=rows.index, columns=INPUTS)


def _sarimax(model, output, rows, past):
    y = _series(past, output)
    X = _inputs(past, y)
    mean, std = model.scale[output]
    scaled = ((X - mean) / std).reindex(rows.index + DAY).set_axis(rows.index)
    names = list(scaled.columns)
    weights = np.array([np.zeros(len(names)) if (p := model.params[(output, hour)]) is None else p[:len(names)]
                        for hour in rows.index.hour])
    values = scaled * weights
    forecast = model.predict(rows, past=past)[output]
    values["own_recent_days"] = forecast - y.mean() - values.sum(axis=1)
    return values


def contributions(forecaster, metric, rows, past):
    """One row per forecast, one column per input. Wind direction adds up its u and v parts."""
    model = forecaster.models[forecaster.choice[metric]]
    parts = []
    for output in columns(metric):
        if model.name == "lstm":
            parts.append(_lstm(model, output, rows, past))
        elif model.name == "sarimax":
            parts.append(_sarimax(model, output, rows, past))
        else:
            parts.append(_per_target(model, output, rows))
    return parts[0] if len(parts) == 1 else sum(p.abs() for p in parts)


def importance(forecaster, rows, past):
    """Average size of each input's effect: metric, model, feature, importance, share."""
    tables = []
    for metric, model in forecaster.choice.items():
        size = contributions(forecaster, metric, rows, past).abs().mean().sort_values(ascending=False)
        tables.append(pd.DataFrame({"metric": metric, "model": model, "feature": size.index,
                                    "importance": size.to_numpy(), "share": (size / size.sum()).to_numpy(),
                                    "position": range(1, len(size) + 1)}))
    return pd.concat(tables, ignore_index=True)
