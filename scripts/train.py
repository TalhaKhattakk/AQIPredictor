"""Train every model, score it on validation and test data, and save the results."""

import argparse
import logging
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentweather import store  # noqa: E402
from agentweather.training import metrics, models  # noqa: E402
from agentweather.training.data import split, truth  # noqa: E402
from agentweather.training.lstm import LstmModel  # noqa: E402
from agentweather.training.sarimax import SarimaxModel  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="parquet file to use instead of Hopsworks")
    parser.add_argument("--out", default=str(ROOT / "artifacts"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    df = pd.read_parquet(args.data) if args.data else store.load("weather_features")
    train, val, test = split(df)
    for name, part in (("train", train), ("validation", val), ("test", test)):
        logging.info("%s: %d rows, %s to %s", name, len(part), part.index[0].date(), part.index[-1].date())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scores = {"validation": {}, "test": {}}
    for model in (models.Naive(), models.RidgeModel(), models.ForestModel(), SarimaxModel(), LstmModel()):
        started = time.time()
        model.fit(train)
        for name, part in (("validation", val), ("test", test)):
            scores[name][model.name] = metrics.score(truth(part), model.predict(part, past=df))
        joblib.dump(model, out / f"{model.name}.joblib", compress=3)
        logging.info("%s done in %.0f s", model.name, time.time() - started)

    table = pd.concat({name: metrics.compare(s) for name, s in scores.items()}, names=["split"])
    table = table.reset_index("split").reset_index(drop=True)
    table.to_csv(out / "scores.csv", index=False)

    shown = table[table["split"] == "validation"]
    print(shown.pivot(index="metric", columns="model", values="rmse").round(3).to_string())
    best = shown.loc[shown.groupby("metric")["rmse"].idxmin(), ["metric", "model", "rmse", "mae", "r2", "gain_pct"]]
    print("\nBest on validation\n" + best.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
