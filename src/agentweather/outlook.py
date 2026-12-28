"""Tomorrow's weather as it was forecast a day ahead, used as an extra input for Ridge and Random Forest.

Today's readings alone say little about a change in the weather, or about smog, which builds up in
calm air and clears with wind and rain. For past hours we use the forecast that was made the day before, never the
weather that really came, so training sees the same kind of input as a live forecast.
"""

import logging

import numpy as np
import pandas as pd

from . import store

log = logging.getLogger(__name__)

HORIZON = 24
WEATHER = ["temperature_c", "humidity_pct", "precipitation_mm", "wind_speed_ms", "pressure_hpa",
           "cloud_cover_pct", "wind_u", "wind_v"]
# next_: at the forecast hour. nextday_: average of the 24 hours up to it.
COLUMNS = [prefix + name for prefix in ("next_", "nextday_") for name in WEATHER]


def add(features, outlook):
    """Features plus the outlook columns. `outlook` is indexed by the hour it is about.

    An hour without an outlook gets the weather 24 hours before it, i.e. "same as today".
    """
    hours = pd.date_range(features.index[0] + pd.Timedelta(hours=1),
                          features.index[-1] + pd.Timedelta(hours=HORIZON), freq="h")
    same_as_today = features[WEATHER].shift(freq=pd.Timedelta(hours=HORIZON)).reindex(hours)
    if outlook is None or outlook.empty:
        log.warning("no weather outlook, using today's weather instead")
        table = same_as_today
    else:
        angle = np.radians(outlook["wind_direction_deg"])
        table = outlook.assign(wind_u=-outlook["wind_speed_ms"] * np.sin(angle),
                               wind_v=-outlook["wind_speed_ms"] * np.cos(angle))
        table = table.reindex(index=hours, columns=WEATHER)
        if table.iloc[-HORIZON:].isna().any(axis=None):
            log.warning("weather outlook is incomplete, filling it with today's weather")
        table = table.fillna(same_as_today)
    table = table.ffill().bfill()  # hours around a gap in the features themselves
    average = table.rolling(HORIZON, min_periods=1).mean()
    ahead = features.index + pd.Timedelta(hours=HORIZON)
    new = [t.reindex(ahead).set_axis(features.index).add_prefix(p)
           for t, p in ((table, "next_"), (average, "nextday_"))]
    return pd.concat([features, *new], axis=1)


def load_features():
    """The feature table from Hopsworks with the outlook columns added."""
    return add(store.load("weather_features"), store.load("weather_outlook", missing_ok=True))
