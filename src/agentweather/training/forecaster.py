"""The forecaster that gets deployed: for each metric, the model that scored best on validation."""

import pandas as pd

from . import metrics
from .data import OUTPUTS, truth

# wind direction is scored from the u and v parts, so both come from the same model
COLUMNS = {"wind_direction_deg": ["wind_u", "wind_v"]}


def columns(metric):
    return COLUMNS.get(metric, [metric])


def best_per_metric(validation_table, current=None, margin=0.01):
    """metric -> name of the model with the lowest validation RMSE (the baseline is left out).

    `current` is the choice in use. A metric keeps its type of model unless another one is
    better by more than `margin`, because smaller differences are mostly chance.
    """
    table = validation_table[validation_table["model"] != "naive"]
    rmse = table.pivot(index="metric", columns="model", values="rmse")
    choice = rmse.idxmin(axis=1).to_dict()
    for metric, model in (current or {}).items():
        if metric in choice and model in rmse and rmse.loc[metric, model] <= rmse.loc[metric].min() * (1 + margin):
            choice[metric] = model
    return choice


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


def should_replace(new_gain, champion_gain, margin=0.1):
    """Champion/challenger rule: a new forecaster goes live only if it does better.

    The gain must be more than `margin` percentage points higher. Two runs on the same data
    already differ by about 0.001.
    """
    return champion_gain is None or new_gain > champion_gain + margin
