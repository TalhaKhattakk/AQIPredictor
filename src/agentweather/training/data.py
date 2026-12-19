"""Time-based split and the true values models are scored against."""

import numpy as np
import pandas as pd

# what every model has to predict, 24 hours ahead
OUTPUTS = ["aqi", "temperature_c", "precipitation_mm", "rain_probability", "humidity_pct",
           "uv_index", "wind_speed_ms", "wind_u", "wind_v"]


def truth(df):
    """Real values 24 hours later, one column per output. Missing where not known."""
    out = pd.DataFrame(index=df.index)
    for name in OUTPUTS:
        if name == "rain_probability":
            out[name] = df["target_rain"]
        elif name == "wind_speed_ms":
            out[name] = np.hypot(df["target_wind_u"], df["target_wind_v"])
        else:
            out[name] = df[f"target_{name}"]
    return out


def split(df, val_fraction=0.15, test_days=14, horizon=24):
    """Oldest rows for training, then validation, then the newest days for the final test.

    Rows just before a boundary are dropped because their targets fall in the next part.
    """
    known = df[df["target_temperature_c"].notna()]
    gap = pd.Timedelta(hours=horizon)
    test_start = known.index[-1] - pd.Timedelta(days=test_days) + pd.Timedelta(hours=1)
    before_test = known[known.index < test_start]
    val_start = before_test.index[int(len(before_test) * (1 - val_fraction))]

    train = known[known.index < val_start - gap]
    val = known[(known.index >= val_start) & (known.index < test_start - gap)]
    test = known[known.index >= test_start]
    return train, val, test
