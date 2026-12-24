"""Run the agents on the latest features and save what they produce."""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentweather import registry, store  # noqa: E402
from agentweather.agents import graph  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true",
                        help="use data/ and artifacts/ instead of Hopsworks, save to artifacts/")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.local:
        features = pd.read_parquet(ROOT / "data" / "features_history.parquet")
        version, forecaster = 0, joblib.load(ROOT / "artifacts" / "forecaster.joblib")
        ledger = None
    else:
        features = store.load("weather_features")
        current = registry.champion()
        if current is None:
            raise SystemExit("No model registered yet. Run scripts/train.py first.")
        version, forecaster = current
        ledger = store.load("forecast_ledger", missing_ok=True)
        if ledger is not None:
            ledger = ledger.reset_index()

    result = graph.build().invoke({"features": features, "forecaster": forecaster,
                                   "model_version": version, "ledger": ledger})

    if args.local:
        result["new_rows"].to_parquet(ROOT / "artifacts" / "forecast_ledger.parquet")
    elif len(result["new_rows"]):
        store.save("forecast_ledger", result["new_rows"])
    shown = result["forecast"].pivot(index="time", columns="metric", values="forecast")
    print(shown.iloc[::4].round(2).to_string())


if __name__ == "__main__":
    main()
