"""Turns raw source data into one clean hourly table with features and targets."""

import numpy as np
import pandas as pd

from .aqi import compute_aqi

POLLUTANTS = ["pm2_5", "pm10", "o3", "no2", "so2", "co"]
WEATHER = [
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "wind_speed_ms",
    "wind_direction_deg",
    "pressure_hpa",
    "cloud_cover_pct",
    "uv_index",
]
BASE = POLLUTANTS + WEATHER

# what the models predict; wind direction is rebuilt from u and v
TARGETS = ["aqi", "temperature_c", "precipitation_mm", "humidity_pct", "uv_index", "wind_u", "wind_v"]
RAIN_MM = 0.1

LAGGED = ["aqi", "pm2_5", "temperature_c", "humidity_pct", "precipitation_mm", "uv_index",
          "wind_u", "wind_v", "pressure_hpa"]
LAGS = [1, 2, 3, 6, 12, 24]
CHANGED = ["aqi", "pm2_5", "temperature_c", "humidity_pct", "pressure_hpa"]
ROLLED = ["aqi", "pm2_5", "temperature_c", "humidity_pct", "wind_speed_ms", "pressure_hpa"]
WINDOWS = [3, 6, 24]


def fuse(frames, start, end):
    """Merge sources onto one UTC hourly grid.

    frames is ordered by priority: a later source only fills what earlier ones are missing.
    """
    grid = pd.date_range(start, end, freq="h", name="time")
    fused = pd.DataFrame(np.nan, index=grid, columns=BASE)
    for frame in frames:
        fused = fused.fillna(frame.reindex(index=grid, columns=BASE))
    return fused


def impute(df, max_ffill=3):
    """Fill what no source could provide, using past values only.

    - rain: 0
    - first max_ffill hours of a gap: last known value (not UV, it changes too fast)
    - after that: same hour on the previous day, then last known value
    """
    missing = df[BASE].isna()
    out = df.copy()
    out["precipitation_mm"] = out["precipitation_mm"].fillna(0.0)

    for col in BASE:
        s = out[col]
        if not s.isna().any():
            continue
        if col != "uv_index":
            s = s.ffill(limit=max_ffill)
        values = s.to_numpy(copy=True)
        for i in np.flatnonzero(np.isnan(values)):
            if i >= 24:
                values[i] = values[i - 24]
        out[col] = pd.Series(values, index=s.index).ffill()

    flags = missing.add_prefix("imputed_").astype(int)
    return out.join(flags)


def add_features(df, timezone):
    out = df.copy()
    out["aqi"] = compute_aqi(out["pm2_5"], out["pm10"])
    out["imputed_aqi"] = out[["imputed_pm2_5", "imputed_pm10"]].max(axis=1)

    angle = np.radians(out["wind_direction_deg"])
    out["wind_u"] = -out["wind_speed_ms"] * np.sin(angle)
    out["wind_v"] = -out["wind_speed_ms"] * np.cos(angle)

    local = out.index.tz_convert(timezone)
    out["hour"], out["day"], out["month"] = local.hour, local.day, local.month
    out["day_of_week"] = local.day_of_week
    out["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    out["year_sin"] = np.sin(2 * np.pi * local.day_of_year / 365.25)
    out["year_cos"] = np.cos(2 * np.pi * local.day_of_year / 365.25)

    new = {}
    for col in LAGGED:
        for lag in LAGS:
            new[f"{col}_lag{lag}"] = out[col].shift(lag)
    for col in CHANGED:
        for hours in (1, 3):
            new[f"{col}_change{hours}"] = out[col].diff(hours)
    for col in ROLLED:
        for window in WINDOWS:
            new[f"{col}_mean{window}"] = out[col].rolling(window).mean()
            new[f"{col}_std{window}"] = out[col].rolling(window).std()
    new["precipitation_mm_sum24"] = out["precipitation_mm"].rolling(24).sum()
    return pd.concat([out, pd.DataFrame(new)], axis=1)


def add_targets(df, horizon=24):
    """Target = value `horizon` hours later. Filled-in values are never used as targets."""
    out = df.copy()
    flag = {"wind_u": ["imputed_wind_speed_ms", "imputed_wind_direction_deg"],
            "wind_v": ["imputed_wind_speed_ms", "imputed_wind_direction_deg"]}
    for col in TARGETS:
        real = df[flag.get(col, [f"imputed_{col}"])].max(axis=1) == 0
        out[f"target_{col}"] = df[col].where(real).shift(-horizon)
    rain = out["target_precipitation_mm"]
    out["target_rain"] = (rain > RAIN_MM).astype(float).where(rain.notna())
    return out


def wind_direction(u, v):
    """Direction the wind blows from, in degrees."""
    return np.degrees(np.arctan2(-u, -v)) % 360


def feature_columns(df):
    skip = {"wind_direction_deg"}  # u and v carry it without the 359 -> 0 jump
    return [c for c in df.columns if c not in skip and not c.startswith(("target_", "imputed_", "next_", "nextday_"))]


def build(frames, start, end, timezone, horizon=24):
    df = add_targets(add_features(impute(fuse(frames, start, end)), timezone), horizon)
    # the first day has no full set of lags
    return df.dropna(subset=feature_columns(df))
