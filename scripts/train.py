"""Train every model, score it on validation and test data, and save the results."""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentweather import outlook, registry  # noqa: E402
from agentweather.training import metrics, models  # noqa: E402
from agentweather.training.data import split, truth  # noqa: E402
from agentweather.training.forecaster import Forecaster, best_per_metric, mean_gain, should_replace  # noqa: E402
from agentweather.training.lstm import LstmModel  # noqa: E402
from agentweather.training.sarimax import SarimaxModel  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", help="parquet file to use instead of Hopsworks")
    parser.add_argument("--out", default=str(ROOT / "artifacts"))
    parser.add_argument("--no-registry", action="store_true", help="train and score only, register nothing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    df = pd.read_parquet(args.data) if args.data else outlook.load_features()
    train, val, test = split(df)
    for name, part in (("train", train), ("validation", val), ("test", test)):
        logging.info("%s: %d rows, %s to %s", name, len(part), part.index[0].date(), part.index[-1].date())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scores = {"validation": {}, "test": {}}
    fitted = {}
    for model in (models.Naive(), models.RidgeModel(), models.ForestModel(), SarimaxModel(), LstmModel()):
        started = time.time()
        model.fit(train)
        for name, part in (("validation", val), ("test", test)):
            scores[name][model.name] = metrics.score(truth(part), model.predict(part, past=df))
        joblib.dump(model, out / f"{model.name}.joblib", compress=3)
        fitted[model.name] = model
        logging.info("%s done in %.0f s", model.name, time.time() - started)

    table = pd.concat({name: metrics.compare(s) for name, s in scores.items()}, names=["split"])
    table = table.reset_index("split").reset_index(drop=True)
    table.to_csv(out / "scores.csv", index=False)

    shown = table[table["split"] == "validation"]
    print(shown.pivot(index="metric", columns="model", values="rmse").round(3).to_string())

    # the deployed forecaster uses, for each metric, the model that did best on validation
    current = None if args.no_registry else registry.champion()
    forecaster = Forecaster(best_per_metric(shown, current[1].choice if current else None), fitted)
    joblib.dump(forecaster, out / "forecaster.joblib", compress=3)
    gain = mean_gain(forecaster, val, df)
    test_gain = mean_gain(forecaster, test, df)
    print("\nChosen per metric: " + ", ".join(f"{k}={v}" for k, v in forecaster.choice.items()))
    print(f"Average gain over the baseline: validation {gain:.1f}%, test {test_gain:.1f}%")

    decision = {"reason": os.getenv("REASON", "manual"), "trained_until": str(train.index[-1]), "validation_gain_pct": gain,
                "test_gain_pct": test_gain, "choice": forecaster.choice}
    if not args.no_registry:
        # both are scored on today's validation data, so the comparison is fair
        decision["champion_version"] = current[0] if current else None
        decision["champion_gain_pct"] = mean_gain(current[1], val, df) if current else None
        decision["replaced"] = should_replace(gain, decision["champion_gain_pct"])
        if decision["replaced"]:
            val_scores = metrics.score(truth(val), forecaster.predict(val, past=df))
            decision["new_version"] = registry.publish(
                forecaster,
                {"validation_gain_pct": gain, "test_gain_pct": test_gain,
                 **{f"val_rmse_{m}": v for m, v in val_scores["rmse"].items()}},
                description=f"Best model per metric, trained until {train.index[-1].date()}",
                extra_files=[out / "scores.csv"],
            )
        logging.info("champion %s: %s", "replaced" if decision["replaced"] else "kept",
                     json.dumps({k: decision[k] for k in ("champion_version", "champion_gain_pct")}))
    (out / "decision.json").write_text(json.dumps(decision, indent=2, default=str))


if __name__ == "__main__":
    main()
