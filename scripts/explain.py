"""SHAP importance of every input for the model in use, saved as a table and as charts."""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentweather import outlook, registry, store  # noqa: E402
from agentweather.explain import importance  # noqa: E402
from agentweather.training.data import split  # noqa: E402

TOP = 20
UNITS = {"aqi": "AQI", "temperature_c": "°C", "precipitation_mm": "mm", "rain_probability": "log-odds",
         "humidity_pct": "%", "uv_index": "UV index", "wind_speed_ms": "m/s", "wind_direction_deg": "m/s, u + v"}


def charts(table, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for metric, part in table.groupby("metric"):
        top = part.nsmallest(10, "position").iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(top["feature"], top["importance"], color="#2a78d6")
        ax.set_xlabel(f"average effect on the forecast ({UNITS[metric]})")
        ax.set_title(f"{metric}: what the {top['model'].iloc[0]} model uses most", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(folder / f"{metric}.png", dpi=120)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="use data/ and artifacts/, save nothing online")
    parser.add_argument("--rows", type=int, default=300, help="validation hours to explain")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.local:
        df = pd.read_parquet(ROOT / "data" / "features_history.parquet")
        version, forecaster = 0, joblib.load(ROOT / "artifacts" / "forecaster.joblib")
    else:
        df = outlook.load_features()
        version, forecaster = registry.champion()

    _, val, _ = split(df)
    rows = val.sample(min(args.rows, len(val)), random_state=42).sort_index()
    table = importance(forecaster, rows, df)
    table = table[table["position"] <= TOP].assign(model_version=int(version),
                                                   time=pd.Timestamp.now(tz="UTC").floor("h"))
    charts(table, ROOT / "artifacts" / "shap")
    table.to_csv(ROOT / "artifacts" / "shap" / "importance.csv", index=False)
    if not args.local:
        store.save("feature_importance", table)
    print(table[table["position"] <= 5].pivot(index="position", columns="metric", values="feature").T.to_string())


if __name__ == "__main__":
    main()
