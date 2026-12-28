"""Evaluate the agents: alert quality, drift sensitivity and LLM failures. Saves nothing to Hopsworks.

    python scripts/evaluate_agents.py alerts     # alerts against what was measured
    python scripts/evaluate_agents.py drift      # false alarms, and how large a change must be
    python scripts/evaluate_agents.py llm        # real failures on purpose (needs GROQ_API_KEY)
"""

import argparse
import logging
import sys
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentweather import outlook, registry, store  # noqa: E402
from agentweather.agents import alert, drift, llm, rules  # noqa: E402
from agentweather.config import get_settings  # noqa: E402
from agentweather.features import RAIN_MM, wind_direction  # noqa: E402
from agentweather.training import metrics  # noqa: E402
from agentweather.training.data import split, truth  # noqa: E402

DAY = pd.Timedelta(hours=24)
FOG = 95  # humidity that counts as fog risk when measured; the limit for forecasts is lower


def load(name, folder):
    return pd.read_parquet(Path(folder) / f"{name}.parquet") if folder else store.load(name)


def load_model(folder):
    return joblib.load(Path(folder) / "forecaster.joblib") if folder else registry.champion()[1]


def measured(features):
    """Measured values as a long table, like a forecast."""
    names = [m for m in dict.fromkeys(rule.metric for rule in rules.RULES) if m != "rain_probability"]
    table = features[names].assign(rain_probability=(features["precipitation_mm"] > RAIN_MM).astype(float))
    return table.rename_axis("time").reset_index().melt("time", var_name="metric", value_name="forecast")


def between(table, start, hours=24):
    return table[(table["time"] >= start) & (table["time"] < start + pd.Timedelta(hours=hours))]


def levels(table, real=False):
    return {h["hazard"]: h["level"] for h in rules.find_hazards(table)
            if not (real and h["hazard"] == "fog_risk" and h["peak_value"] < FOG)}


def compare_days(forecast, real, days, copied=False):
    """One row per day and hazard: forecast level and measured level, 0 for no hazard.

    `copied` means the forecast is yesterday's measured values, which need the limit for those.
    """
    rows = []
    for day in days:
        said, was = levels(between(forecast, day), real=copied), levels(between(real, day), real=True)
        rows += [{"day": day, "hazard": h, "forecast": said.get(h, 0), "measured": was.get(h, 0)}
                 for h in rules.BY_HAZARD]
    return pd.DataFrame(rows)


def summary(table):
    said, was = table["forecast"] > 0, table["measured"] > 0
    both = table[said & was]
    return pd.Series({"days with hazard": was.sum(), "caught": (said & was).sum(), "missed": (~said & was).sum(),
                      "false alarms": (said & ~was).sum(), "right level": (both["forecast"] == both["measured"]).sum(),
                      "too low": (both["forecast"] < both["measured"]).sum(),
                      "too high": (both["forecast"] > both["measured"]).sum()})


def evaluate_alerts(features, forecaster, folder):
    real = measured(features)

    print("\nLive alerts against the highest level measured in the 24 hours after them")
    for time, row in load("alerts", folder).sort_index().iterrows():
        window = between(real, time.floor("h"))
        window = window[window["metric"] == row["metric"]]
        level = levels(window, real=True).get(row["hazard"], 0)
        values = window["forecast"]
        worst = values.min() if rules.BY_HAZARD[row["hazard"]].below else values.max()
        note = "" if len(values) == 24 else f"  (only {len(values)} of 24 hours known)"
        print(f"{time:%d %b %H:%M}  {row['hazard']:12} said {row['level_name']:8} {row['peak_value']:6.0f}   "
              f"measured {rules.LEVELS.get(level, 'none'):8} {worst:6.0f}{note}")

    print("\nLive AQI forecasts, hour by hour")
    ledger = load("forecast_ledger", folder)
    aqi = ledger[ledger["metric"] == "aqi"].rename_axis("time")
    aqi = aqi.assign(real=features["aqi"].reindex(aqi.index)).dropna(subset=["real"])
    for limit in (151, 201, 301):
        was = aqi["real"] >= limit
        for name, said in (("forecast", aqi["forecast"] >= limit), ("same as yesterday", aqi["value_now"] >= limit)):
            print(f"AQI {limit}+  {name:18} caught {(said & was).sum():3} of {was.sum():3}, "
                  f"false {(said & ~was).sum():3} of {said.sum():3}")

    # what the rules would have said every day with the model in use, on days it was not trained on
    train, validation, _ = split(features)
    days = features[features.index >= validation.index[0] - DAY]
    predicted = forecaster.predict(days, past=features)
    predicted.index += DAY
    predicted = predicted.rename_axis("time").reset_index().melt("time", var_name="metric", value_name="forecast")
    naive = real.assign(time=real["time"] + DAY)
    starts = pd.date_range(validation.index[0].ceil("D"), features.index[-1] - DAY, freq="D")
    print(f"\nReplay, one check a day, {starts[0].date()} to {starts[-1].date()} ({len(starts)} days)")
    for name, table in (("model in use", predicted), ("same as yesterday", naive)):
        compared = compare_days(table, real, starts, copied=table is naive)
        print(f"\n{name}\n" + compared.groupby("hazard").apply(summary, include_groups=False).to_string())
        air = compared[compared["hazard"] == "air_quality"]
        print("air quality days, forecast level (rows) against measured level (columns)")
        print(pd.crosstab(air["forecast"], air["measured"]).to_string())


# changes that could really happen, applied to one week of live data
FAULTS = {
    "AQI at one third (other source)": ("aqi", lambda x: x / 3),
    "AQI doubled": ("aqi", lambda x: (x * 2).clip(upper=500)),
    "temperature in Fahrenheit": ("temperature_c", lambda x: x * 1.8 + 32),
    "temperature stuck": ("temperature_c", lambda x: x * 0 + x.iloc[0]),
    "humidity as a fraction": ("humidity_pct", lambda x: x / 100),
    "wind in km/h": ("wind_speed_ms", lambda x: x * 3.6),
    "UV always 0": ("uv_index", lambda x: x * 0),
}
SHIFTS = [0, 0.5, 1, 1.5, 2, 3]


def evaluate_drift(features, forecaster):
    settings = get_settings().section("drift")
    train, validation, _ = split(features)
    window = pd.Timedelta(days=settings["window_days"])
    limits = {m: max(settings["psi_threshold"], v) for m, v in drift.usual_psi(train, window).items()}
    ends = pd.date_range(validation.index[0] + window, features.index[-1], freq="7D")

    weeks = []
    for end in ends:
        reference = drift._same_season(train, end)
        weeks.append((reference if len(reference) >= drift.MIN_REFERENCE else train, features.loc[end - window:end]))

    def flagged(change, metric):
        hits = [drift.psi(ref[metric].to_numpy(), change(week[metric], ref[metric]).to_numpy()) > limits[metric]
                for ref, week in weeks]
        return f"{sum(hits)}/{len(hits)}"

    print(f"\nData drift: weeks flagged out of {len(ends)}, after shifting the week by a number of standard deviations")
    table = {m: {f"{s:g} sd": flagged(lambda x, ref, s=s: x + s * ref.std(), m) for s in SHIFTS} for m in drift.WATCHED}
    print(pd.DataFrame(table).T.assign(limit=pd.Series(limits).round(2)).to_string())
    print("\nData drift: weeks flagged with a fault in the data")
    for name, (metric, change) in FAULTS.items():
        print(f"{name:34} {flagged(lambda x, ref: change(x), metric)}")

    print("\nModel drift: error ratio of each week on days the model was not trained on")
    days = pd.concat([validation, features[features.index > validation.index[-1]]])
    days = days[days["target_aqi"].notna()]
    predicted, real = forecaster.predict(days, past=features), truth(days)
    usual = metrics.score(truth(validation), forecaster.predict(validation, past=features))["rmse"]
    ratios = pd.DataFrame({end: metrics.score(real.loc[end - window:end], predicted.loc[end - window:end])["rmse"] / usual
                           for end in ends if len(real.loc[end - window:end]) >= settings["min_forecasts"]}).T
    limit = settings["model_error_ratio"]
    print(pd.DataFrame({"weeks above limit": (ratios > limit).sum(), "median": ratios.median(),
                        "highest": ratios.max()}).round(2).to_string())
    print(f"weeks that would start training: {(ratios > limit).any(axis=1).sum()} of {len(ratios)}")
    print(f"without the two rain metrics: "
          f"{(ratios.drop(columns=['precipitation_mm', 'rain_probability']) > limit).any(axis=1).sum()} of {len(ratios)}")


def evaluate_llm():
    """Break the LLM in different ways and see who writes the alert in the end."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    forecast = pd.DataFrame({"time": pd.date_range(now, periods=24, freq="h"), "metric": "aqi",
                             "forecast": np.linspace(120, 320, 24)})
    settings = get_settings()
    normal = settings.section("llm")

    def with_settings(**changes):
        section = {**normal, **changes}
        return mock.patch.object(type(settings), "section", lambda self, name, real=type(settings).section:
                                 section if name == "llm" else real(self, name))

    def spoil(text):
        """A real reply with every number made up."""
        return lambda *args: llm._groq(*args).replace("320", "480") if text == "number" else text

    cases = {
        "normal call": ({}, None),
        "main model does not exist": ({"primary_model": "no-such-model"}, None),
        "both models do not exist": ({"primary_model": "no-such-model", "backup_model": "no-such-model-2"}, None),
        "no answer in time": ({"timeout_s": 0.01}, None),
        "wrong AQI in the reply": ({}, spoil("number")),
        "reply is not JSON": ({}, spoil("Stay indoors tonight.")),
        "empty reply": ({}, spoil("")),
    }
    rows = []
    for name, (changes, send) in cases.items():
        with with_settings(**changes):
            result = alert.run({"forecast": forecast, "now": now}, send=send, pause=0.5)
        row = result["new_alerts"].iloc[0]
        failed = llm.failures(result["calls"])
        rows.append({"case": name, "calls": len(result["calls"]), "logged failures": len(failed),
                     "written by": row["written_by"], "seconds": sum(c["latency_ms"] for c in result["calls"]) / 1000,
                     "all messages": all(row[who] for who in rules.AUDIENCES),
                     "first error": failed["error"].iloc[0][:90] if len(failed) else ""})
    print("\n" + pd.DataFrame(rows).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=["alerts", "drift", "llm"])
    parser.add_argument("--data", help="folder with saved tables (parquet) instead of Hopsworks")
    parser.add_argument("--model", help="folder with forecaster.joblib instead of the registry")
    args = parser.parse_args()
    logging.basicConfig(level=logging.ERROR)

    if args.part == "llm":
        return evaluate_llm()
    features = outlook.add(load("weather_features", args.data), load("weather_outlook", args.data))
    forecaster = load_model(args.model)
    if args.part == "alerts":
        evaluate_alerts(features, forecaster, args.data)
    else:
        evaluate_drift(features, forecaster)


if __name__ == "__main__":
    main()
