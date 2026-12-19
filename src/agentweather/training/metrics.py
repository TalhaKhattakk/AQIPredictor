"""Scores for each forecast metric."""

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, r2_score, roc_auc_score

from ..features import wind_direction
from .data import OUTPUTS


def _errors(y, p):
    err = p - y
    return {"rmse": float(np.sqrt((err**2).mean())), "mae": float(err.abs().mean())}


def angle_error(a, b):
    """Smallest difference between two directions, 0 to 180 degrees."""
    return ((a - b + 180) % 360 - 180).abs()


def score(real, predicted):
    """One row per metric. Wind u and v are scored together as a direction."""
    rows = {}
    for name in OUTPUTS:
        if name in ("wind_u", "wind_v"):
            continue
        ok = real[name].notna()
        y, p = real.loc[ok, name], predicted.loc[ok, name]
        rows[name] = {**_errors(y, p), "r2": r2_score(y, p), "n": len(y)}
        if name == "rain_probability":
            rows[name]["brier"] = brier_score_loss(y, p)
            rows[name]["roc_auc"] = roc_auc_score(y, p) if y.nunique() == 2 else np.nan

    ok = real["wind_u"].notna()
    diff = angle_error(wind_direction(real.loc[ok, "wind_u"], real.loc[ok, "wind_v"]),
                       wind_direction(predicted.loc[ok, "wind_u"], predicted.loc[ok, "wind_v"]))
    # R2 has no meaning for an angle
    rows["wind_direction_deg"] = {"rmse": float(np.sqrt((diff**2).mean())), "mae": float(diff.mean()),
                                  "r2": np.nan, "n": int(ok.sum())}
    return pd.DataFrame(rows).T.rename_axis("metric")


def compare(scores, baseline="naive"):
    """Stack scores of several models and add the RMSE gain over the baseline in percent."""
    table = pd.concat(scores, names=["model"]).reset_index()
    base = table[table["model"] == baseline].set_index("metric")["rmse"]
    table["gain_pct"] = 100 * (1 - table["rmse"] / table["metric"].map(base))
    return table
