"""Hourly run: fetch the last few days, build features and save them.

Going back a few days fills the lag features and picks up hours an earlier run missed.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentweather import pipeline, store  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=4)
    parser.add_argument("--local", action="store_true", help="do not save to Hopsworks")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    end = pd.Timestamp.now(tz="UTC").floor("h")
    start = end - pd.Timedelta(days=args.days)
    raw = pipeline.fetch_sources(start, end)
    df = pipeline.build_features(raw, start, end)
    station = pipeline.fetch_station()
    day_ahead = pipeline.fetch_outlook(start, end)

    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    raw_df = pipeline.raw_table(raw, station)
    raw_df.to_parquet(out / "raw_latest.parquet")
    df.to_parquet(out / "features_latest.parquet")

    logging.info("sources used: %s", ", ".join(raw))
    logging.info("%d rows, %d columns, %s to %s", *df.shape, df.index[0], df.index[-1])
    shown = ["aqi", "pm2_5", "pm10", "temperature_c", "precipitation_mm", "humidity_pct",
             "uv_index", "wind_speed_ms", "wind_direction_deg"]
    print(df[shown].tail(3).round(1).T.to_string())
    if station:
        print(f"Nearest station: {station['station']} ({station['distance_km']} km), "
              f"AQI {station['aqicn_aqi']:.0f}")

    if not args.local:
        store.save("raw_observations", raw_df)
        store.save("weather_features", df)
        if day_ahead is not None:
            store.save("weather_outlook", day_ahead)


if __name__ == "__main__":
    main()
