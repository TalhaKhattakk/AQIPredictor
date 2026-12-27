"""Run the agents on the latest features and save what they produce."""

import argparse
import logging
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentweather import outlook, registry, store  # noqa: E402
from agentweather.agents import graph, llm  # noqa: E402


def _earlier(name):
    table = store.load(name, missing_ok=True)
    return None if table is None else table.reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true",
                        help="use data/ and artifacts/ instead of Hopsworks, save to artifacts/")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.local:
        features = pd.read_parquet(ROOT / "data" / "features_history.parquet")
        version, forecaster = 0, joblib.load(ROOT / "artifacts" / "forecaster.joblib")
        ledger = alert_log = report_log = drift_log = None
    else:
        features = outlook.load_features()
        current = registry.champion()
        if current is None:
            raise SystemExit("No model registered yet. Run scripts/train.py first.")
        version, forecaster = current
        ledger, alert_log, report_log, drift_log = map(
            _earlier, ("forecast_ledger", "alerts", "weather_reports", "drift_log"))

    result = graph.build().invoke({"features": features, "forecaster": forecaster,
                                   "model_version": version, "ledger": ledger,
                                   "alert_log": alert_log, "report_log": report_log,
                                   "drift_log": drift_log})

    tables = {"forecast_ledger": result["new_rows"], "alerts": result["new_alerts"],
              "weather_reports": result["new_report"], "drift_log": result["drift"],
              "agent_calls": pd.DataFrame(result["calls"]), "agent_failures": llm.failures(result["calls"])}
    for name, table in tables.items():
        if table.empty:
            continue
        if args.local:
            table.to_parquet(ROOT / "artifacts" / f"{name}.parquet")
        else:
            store.save(name, table)
    shown = result["forecast"].pivot(index="time", columns="metric", values="forecast")
    print(shown.iloc[::4].round(2).to_string())
    for _, row in result["new_alerts"].iterrows():
        print(f"\n{row['facts']} [{row['written_by']}]\n  {row['public']}")
    for _, row in result["new_report"].iterrows():
        print(f"\n{row['headline']} [{row['reason']}, {row['written_by']}]\n{row['body']}")

    if len(result["drift"]):
        print("\n" + result["drift"].drop(columns="time").round(3).to_string(index=False))

    broken = [c["agent"] for c in result["calls"] if c["status"] == "crash"]
    if broken:  # everything else is saved by now, so make the problem visible
        raise SystemExit(f"stopped with an error: {', '.join(broken)}")


if __name__ == "__main__":
    main()
