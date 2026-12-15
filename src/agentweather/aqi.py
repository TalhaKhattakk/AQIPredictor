"""US EPA air quality index from PM2.5 and PM10."""

import numpy as np
import pandas as pd

# (low conc, high conc, low AQI, high AQI), EPA breakpoints as revised in 2024
PM25 = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
]
PM10 = [
    (0, 54, 0, 50),
    (55, 154, 51, 100),
    (155, 254, 101, 150),
    (255, 354, 151, 200),
    (355, 424, 201, 300),
    (425, 604, 301, 500),
]


def sub_index(conc, table, decimals):
    """AQI for one pollutant. The scale stops at 500."""
    if conc is None or np.isnan(conc) or conc < 0:
        return np.nan
    step = 10**decimals
    conc = np.floor(conc * step + 1e-9) / step  # EPA truncates, it does not round
    for c_low, c_high, i_low, i_high in table:
        if conc <= c_high:
            return float(round((i_high - i_low) / (c_high - c_low) * (conc - c_low) + i_low))
    return 500.0


def _nowcast_window(values):
    """EPA NowCast for PM: up to 12 hourly values, oldest first, recent hours weigh more."""
    newest_first = values[::-1]
    ok = ~np.isnan(newest_first)
    if ok[:3].sum() < 2:
        return np.nan
    valid = newest_first[ok]
    ratio = valid.min() / valid.max() if valid.max() > 0 else 1.0
    weights = max(ratio, 0.5) ** np.arange(len(newest_first))[ok]
    return float((weights * valid).sum() / weights.sum())


def nowcast(series):
    return series.rolling(12, min_periods=2).apply(_nowcast_window, raw=True)


def compute_aqi(pm2_5: pd.Series, pm10: pd.Series) -> pd.Series:
    """Hourly AQI: the worse of the two pollutants after NowCast averaging."""
    a = nowcast(pm2_5).map(lambda c: sub_index(c, PM25, 1))
    b = nowcast(pm10).map(lambda c: sub_index(c, PM10, 0))
    return pd.concat([a, b], axis=1).max(axis=1)
