"""Collects everything the page shows into one dictionary. It only reads."""

import base64
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from agentweather import store
from agentweather.config import get_settings

FIGURES = Path(__file__).resolve().parents[1] / "notebooks" / "figures"

# metric -> (title, unit, decimals)
METRICS = {
    "aqi": ("Air quality index", "", 0),
    "temperature_c": ("Temperature", "°C", 1),
    "rain_probability": ("Chance of rain", "%", 0),
    "precipitation_mm": ("Rain amount", "mm per hour", 2),
    "humidity_pct": ("Humidity", "%", 0),
    "uv_index": ("UV index", "", 1),
    "wind_speed_ms": ("Wind speed", "m/s", 1),
    "wind_direction_deg": ("Wind direction", "", 0),
}
AQI_LIMITS = [50, 100, 150, 200, 300, 500]
AGENTS = {"alert_agent": "Alert Agent", "weather_report_agent": "Weather Report Agent",
          "drift_agent": "Drift Agent", "forecast_agent": "Forecast Agent"}
MODELS = {"lstm": "LSTM", "random_forest": "Random Forest", "ridge": "Ridge", "sarimax": "SARIMAX"}
# section -> charts: (file, finding, what the chart shows)
EDA = {
    "AQI": [("aqi_time", "AQI is highest in winter and around midnight",
             "Left: average AQI of each day. Right: average AQI for each hour of the day, by season."),
            ("aqi_distribution", "About half of all hours are unhealthy or worse",
             "Left: number of hours at each AQI value. Right: share of hours in each health category."),
            ("aqi_drivers", "AQI rises with humidity and falls with wind",
             "Average AQI at different wind speeds, and at different humidity levels in winter.")],
    "Temperature": [("temperature", "Clear daily and yearly cycles",
             "Left: lowest, average and highest temperature per month. Right: average for each hour of the day.")],
    "Rain": [("precipitation", "Rain falls in about 5% of hours, mostly in July and August",
             "Left: share of hours with rain per month. Right: how much rain falls in a rainy hour.")],
    "Humidity": [("humidity", "High in the monsoon and in winter fog, low in April and May",
             "Left: average humidity per month. Right: average for each hour of the day.")],
    "UV index": [("uv", "Zero at night, peaks at noon, highest in June",
             "Left: highest UV index per month. Right: average for each hour of the day.")],
    "Wind": [("wind", "Mostly light, and calmest in winter",
             "Left: average wind speed per month. Right: how often the wind blows from each direction.")],
    "All metrics": [("autocorrelation", "Correlation of each metric with its own past values",
             "How similar a value is to the value some hours before. 1 means the same pattern, 0 means no link. The dashed line is 24 hours."),
                    ("correlations", "Correlation between the metrics",
             "1 means two values rise together, -1 means one falls when the other rises, 0 means no link.")],
}
# table -> days to read, None for all of it
TABLES = {"weather_features": 9, "forecast_ledger": 7, "feature_importance": 8, "alerts": None,
          "weather_reports": None, "drift_log": None, "agent_calls": None, "agent_failures": None}


def load_tables(now):
    def load(name):
        days = TABLES[name]
        since = None if days is None else (now - pd.Timedelta(days=days)).to_pydatetime()
        columns = [m for m in METRICS if m != "rain_probability"] if name == "weather_features" else None
        table = store.load(name, missing_ok=True, since=since, columns=columns)
        return pd.DataFrame() if table is None else table.reset_index()

    store._project()  # log in once, before the threads start
    with ThreadPoolExecutor(4) as pool:
        return dict(zip(TABLES, pool.map(load, TABLES)))


def local(time):
    """A UTC time as Lahore wall clock time, 2026-12-25T13:00."""
    time = pd.Timestamp(time)
    time = time.tz_localize("UTC") if time.tz is None else time
    return time.tz_convert(get_settings().city.timezone).strftime("%Y-%m-%dT%H:%M")


def level(aqi):
    return next(i for i, limit in enumerate(AQI_LIMITS) if round(aqi) <= limit)


def input_name(feature):
    """pm2_5_lag24 -> PM2.5, 24 h ago"""
    base, detail = feature, ""
    for start, text in (("next_", ", 24 h forecast"), ("nextday_", ", forecast average of the next 24 h")):
        if base.startswith(start):
            base, detail = base[len(start):], text
    for pattern, text in ((r"_lag(\d+)$", "{} h ago"), (r"_mean(\d+)$", "{} h average"),
                          (r"_std(\d+)$", "{} h spread"), (r"_change(\d+)$", "{} h change"),
                          (r"_sum(\d+)$", "{} h total")):
        if match := re.search(pattern, base):
            base, detail = base[:match.start()], ", " + text.format(match[1])
    names = {"aqi": "AQI", "pm2_5": "PM2.5", "pm10": "PM10", "o3": "Ozone", "no2": "NO₂", "so2": "SO₂",
             "co": "CO", "temperature_c": "Temperature", "humidity_pct": "Humidity", "uv_index": "UV index",
             "precipitation_mm": "Rain", "pressure_hpa": "Pressure", "cloud_cover_pct": "Cloud cover",
             "wind_speed_ms": "Wind speed", "wind_u": "Wind, west to east", "wind_v": "Wind, south to north",
             "hour_sin": "Hour of day (sin)", "hour_cos": "Hour of day (cos)",
             "year_sin": "Time of year (sin)", "year_cos": "Time of year (cos)"}
    return names.get(base, base.replace("_", " ").capitalize()) + detail


def points(times, values):
    return [[local(t), round(float(v), 3)] for t, v in zip(times, values)]


def forecast_part(past, ledger, now):
    ahead = ledger[ledger["time"] > now] if len(ledger) else ledger
    if past.empty or ahead.empty:
        return {"now": None}
    past = past[past["time"] > past["time"].max() - pd.Timedelta(hours=48)]
    earlier = ledger[ledger["time"].between(past["time"].min(), past["time"].max())]
    metrics = []
    for key, (title, unit, decimals) in METRICS.items():
        scale = 100 if key == "rain_probability" else 1
        rows = ahead[ahead["metric"] == key].sort_values("time")
        before = past[["time", key]].dropna() if key in past else past[:0]
        old = earlier[earlier["metric"] == key].sort_values("time")
        metrics.append({
            "key": key, "title": title, "unit": unit, "decimals": decimals,
            "past": points(before["time"], before[key]) if len(before) else [],
            "earlier": points(old["time"], old["forecast"] * scale),
            "ahead": points(rows["time"], rows["forecast"] * scale)})
    latest = past.iloc[-1]
    aqi = ahead[ahead["metric"] == "aqi"].set_index("time")["forecast"]
    return {
        "now": {"time": local(latest["time"]), "aqi": round(latest["aqi"]), "level": level(latest["aqi"]),
                "temperature": round(latest["temperature_c"]), "humidity": round(latest["humidity_pct"]),
                "wind": round(float(latest["wind_speed_ms"]), 1), "direction": float(latest["wind_direction_deg"]),
                "uv": round(float(latest["uv_index"]), 1)},
        "peak": {"aqi": round(aqi.max()), "level": level(aqi.max()), "time": local(aqi.idxmax())},
        "rain": round(max(v for _, v in metrics[2]["ahead"])),
        "made": local(ledger["made_at"].max()), "metrics": metrics}


def accuracy_part(features, ledger):
    """Finished forecasts against what was measured, and against simply repeating yesterday."""
    if features.empty or ledger.empty:
        return []
    real, parts = features.set_index("time").sort_index(), []
    for key, (title, unit, decimals) in METRICS.items():
        if key not in real:  # chance of rain has no measured value to compare with
            continue
        made = ledger[ledger["metric"] == key].set_index("time")["forecast"]
        both = pd.DataFrame({"real": real[key], "made": made, "naive": real[key].shift(freq="24h")}).dropna()
        if both.empty:
            continue
        miss = both[["made", "naive"]].sub(both["real"], axis=0).abs()
        if key == "wind_direction_deg":
            miss = miss.where(miss <= 180, 360 - miss)
        parts.append({"key": key, "title": title, "unit": unit, "decimals": decimals, "hours": len(both),
                      "past": points(both.index, both["real"]), "earlier": points(both.index, both["made"]), "ahead": [],
                      "ours": round(miss["made"].mean(), 3), "naive": round(miss["naive"].mean(), 3)})
    return parts


def agent_part(t):
    """What each agent does, and the last thing it did."""
    ledger, alerts, reports, drift = (t[n] for n in ("forecast_ledger", "alerts", "weather_reports", "drift_log"))

    def last(table, column="time"):
        return local(table[column].max()) if len(table) else None

    newest = ledger.sort_values("made_at").iloc[-1] if len(ledger) else None
    return [
        {"name": "Forecast Agent", "does": "Runs the model every hour and saves the next 24 hours.", "what": "Last forecast",
         "last": last(ledger, "made_at"),
         "note": "" if newest is None else f"Model version {newest['model_version']} in use"},
        {"name": "Alert Agent", "does": "Checks the forecast against hazard limits and writes alerts.", "what": "Last alert",
         "last": last(alerts),
         "note": f"{len(alerts)} alerts so far"},
        {"name": "Weather Report Agent", "does": "Writes a weather report every day and after each alert.", "what": "Last report",
         "last": last(reports),
         "note": f"{len(reports)} reports so far"},
        {"name": "Drift Agent", "does": "Checks for data and model drift and can start retraining.", "what": "Last check",
         "last": last(drift),
         "note": f"{int(drift['drifted'].sum()) if len(drift) else 0} of {len(drift)} checks found drift"}]


def alert_rows(alerts):
    return [{"time": local(a["time"]), "level": a["level_name"], "facts": a["facts"], "public": a["public"],
             "sensitive": a["sensitive_groups"], "workers": a["outdoor_workers"]} for _, a in alerts.iterrows()]


def call_rows(calls, extra):
    if calls.empty:
        return []
    calls = calls.sort_values("time", ascending=False).head(100)
    calls = calls.assign(time=calls["time"].map(local), agent=calls["agent"].replace(AGENTS))
    if "error" in extra:  # provider errors can name the account
        calls["error"] = calls["error"].str.replace(r"org_\w+", "org", regex=True).str[:200]
    return calls[["time", "agent", "model", "attempt", "status", *extra]].to_dict("records")


def drift_part(log):
    if log.empty:
        return {"last": None, "logged": 0, "few": False, "events": [], "latest": [], "checks": []}
    log = log.sort_values("time", ascending=False)
    shown = log.assign(metric=[METRICS[m][0] if m in METRICS else input_name(m) for m in log["metric"]],
                       type=log["drift_type"], share=100 * log["score"] / log["threshold"])
    newest = shown["time"] == shown["time"].max()
    shown["time"] = shown["time"].map(local)
    shown = shown.round({"score": 2, "threshold": 2, "share": 1})
    keep = ["time", "metric", "type", "score", "threshold", "share", "action", "detail"]
    latest = shown[newest].dropna(subset="share").sort_values("share", ascending=False)
    rows = shown[keep].astype(object).where(shown[keep].notna(), None)
    return {"last": shown["time"].iloc[0], "logged": len(log),
            "few": bool(latest.loc[latest["type"] == "model", "detail"].str.contains("too few").any()),
            "events": rows[shown["drifted"]].to_dict("records"),
            "latest": latest[keep].to_dict("records"), "checks": rows.head(96).to_dict("records")}


def why_part(importance):
    if importance.empty:
        return []
    importance = importance[importance["time"] == importance["time"].max()]
    parts = []
    for metric, (title, _, _) in METRICS.items():
        rows = importance[importance["metric"] == metric].nlargest(10, "share")
        if len(rows):
            model = rows["model"].iloc[0]
            parts.append({"title": title, "model": MODELS.get(model, model), "time": local(rows["time"].iloc[0]),
                          "inputs": [[input_name(f), round(100 * s, 2)] for f, s in zip(rows["feature"], rows["share"])]})
    return parts


def eda_part():
    def image(name):
        return "data:image/png;base64," + base64.b64encode((FIGURES / f"{name}.png").read_bytes()).decode()
    return [{"name": name, "charts": [{"text": text, "label": label, "image": image(file)} for file, text, label in charts]}
            for name, charts in EDA.items()]


def collect():
    now = pd.Timestamp.now("UTC").floor("h")
    t = load_tables(now)
    alerts, report = t["alerts"], t["weather_reports"]
    active = alerts
    if len(alerts):
        alerts = alerts.sort_values("time", ascending=False)
        active = alerts[pd.to_datetime(alerts["ends"], utc=True) >= now].drop_duplicates("hazard")
    if len(report):
        last = report.sort_values("time").iloc[-1]
        report = {"headline": last["headline"], "body": last["body"], "time": local(last["time"]), "by": last["written_by"]}
    else:
        report = None
    return {
        **forecast_part(t["weather_features"], t["forecast_ledger"], now),
        "accuracy": accuracy_part(t["weather_features"], t["forecast_ledger"]), "agents": agent_part(t),
        "active": alert_rows(active), "alerts": alert_rows(alerts.head(20)), "report": report,
        "counts": {"forecasts": len(t["forecast_ledger"]), "alerts": len(alerts),
                   "calls": len(t["agent_calls"]), "failures": len(t["agent_failures"])},
        "calls": call_rows(t["agent_calls"], ["latency_ms"]),
        "failures": call_rows(t["agent_failures"], ["handled_by", "error"]),
        "drift": drift_part(t["drift_log"]), "why": why_part(t["feature_importance"]), "eda": eda_part()}
