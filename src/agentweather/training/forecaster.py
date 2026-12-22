"""The forecaster that gets deployed: for each metric, the model that scored best on validation."""

import pandas as pd

from . import metrics
from .data import OUTPUTS, truth

# wind direction is scored from the u and v parts, so both come from the same model
COLUMNS = {"wind_direction_deg": ["wind_u", "wind_v"]}


def columns(metric):
    return COLUMNS.get(metric, [metric])


def best_per_metric(validation_table):
    """metric -> name of the model with the lowest validation RMSE (the baseline is left out)."""
    table = validation_table[validation_table["model"] != "naive"]
    best = table.loc[table.groupby("metric")["rmse"].idxmin()]
    return dict(zip(best["metric"], best["model"]))


class Forecaster:
    name = "forecaster"

    def __init__(self, choice, models):
        self.choice = dict(choice)
        self.models = {name: models[name] for name in sorted(set(self.choice.values()))}
        covered = [c for metric in self.choice for c in columns(metric)]
        missing = set(OUTPUTS) - set(covered)
        if missing:
            raise ValueError(f"no model chosen for {sorted(missing)}")

    def predict(self, df, past=None):
        by_model = {name: model.predict(df, past=past) for name, model in self.models.items()}
        result = pd.DataFrame(index=df.index)
        for metric, name in self.choice.items():
            for column in columns(metric):
                result[column] = by_model[name][column]
        return result[OUTPUTS]


def mean_gain(model, part, past):
    """Average RMSE gain over the naive baseline across all metrics, in percent."""
    from .models import Naive

    real = truth(part)
    scores = {"naive": metrics.score(real, Naive().predict(part)),
              "model": metrics.score(real, model.predict(part, past=past))}
    table = metrics.compare(scores)
    return float(table.loc[table["model"] == "model", "gain_pct"].mean())


def should_replace(new_gain, champion_gain):
    """Champion/challenger rule: a new forecaster goes live only if it does better."""
    return champion_gain is None or new_gain > champion_gain
