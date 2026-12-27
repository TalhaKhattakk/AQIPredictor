"""Download past data in chunks and run it through the same feature code as the hourly run."""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentweather import pipeline, store  # noqa: E402
from agentweather.config import get_settings  # noqa: E402


def download(start, end, chunk_days=90):
    """Raw frames by source, and the day-ahead forecasts. Stops if a source misses a whole chunk."""
    parts, outlooks = {}, []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + pd.Timedelta(days=chunk_days) - pd.Timedelta(hours=1), end)
        logging.info("%s to %s", chunk_start.date(), chunk_end.date())
        got = pipeline.fetch_sources(chunk_start, chunk_end, live=False)
        lost = pipeline.required_sources() - set(got)
        day_ahead = pipeline.fetch_outlook(chunk_start, chunk_end)
        if day_ahead is None:
            lost.add("openmeteo_day_ahead")
        if lost:
            raise SystemExit(f"{', '.join(sorted(lost))} failed for {chunk_start.date()}, "
                             "nothing saved. Try again later.")
        for name, df in got.items():
            parts.setdefault(name, []).append(df)
        outlooks.append(day_ahead)
        chunk_start = chunk_end + pd.Timedelta(hours=1)
    day_ahead = pd.concat(outlooks)  # chunks overlap by a day
    day_ahead = day_ahead[~day_ahead.index.duplicated(keep="last")]
    return {name: pd.concat(dfs) for name, dfs in parts.items()}, day_ahead


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=get_settings().section("backfill")["start_date"])
    parser.add_argument("--local", action="store_true", help="do not save to Hopsworks")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    start = pd.Timestamp(args.start, tz="UTC")
    end = pd.Timestamp.now(tz="UTC").floor("h")
    raw, day_ahead = download(start, end)
    df = pipeline.build_features(raw, start, end)

    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    raw_df = pipeline.raw_table(raw)
    raw_df.to_parquet(out / "raw_history.parquet")
    df.to_parquet(out / "features_history.parquet")
    day_ahead.to_parquet(out / "outlook_history.parquet")
    logging.info("%d rows, %d columns, %s to %s", *df.shape, df.index[0], df.index[-1])

    if not args.local:
        store.save("raw_observations", raw_df)
        store.save("weather_features", df)
        store.save("weather_outlook", day_ahead)


if __name__ == "__main__":
    main()
