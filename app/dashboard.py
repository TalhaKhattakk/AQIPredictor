"""AgentWeather dashboard. Reads everything from Hopsworks; it never writes."""

import os
import re
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentweather import store  # noqa: E402
from agentweather.config import get_settings  # noqa: E402

BLUE, GREY, GRID, INK = "#257de0", "#8c8c8c", "#e8e8e8", "#666666"

# metric -> (title, unit, decimals)
METRICS = {
    "aqi": ("Air quality index (AQI)", "", 0),
    "temperature_c": ("Temperature", "°C", 1),
    "rain_probability": ("Chance of rain", "%", 0),
    "precipitation_mm": ("Rain amount", "mm per hour", 2),
    "humidity_pct": ("Humidity", "%", 0),
    "uv_index": ("UV index", "", 1),
    "wind_speed_ms": ("Wind speed", "m/s", 1),
    "wind_direction_deg": ("Wind direction", "", 0),
}
AQI_LEVELS = [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"),
              (200, "Unhealthy"), (300, "Very unhealthy"), (500, "Hazardous")]
AGENTS = {"alert_agent": "Alert Agent", "weather_report_agent": "Weather Report Agent",
          "drift_agent": "Drift Agent", "forecast_agent": "Forecast Agent"}
EDA = {
    "AQI": [("aqi_time", "AQI is highest in winter and around midnight."),
            ("aqi_distribution", "About half of all hours are unhealthy or worse."),
            ("aqi_drivers", "AQI rises with humidity and falls with wind and warmth.")],
    "Temperature": [("temperature", "Smooth daily and yearly cycles.")],
    "Rain": [("precipitation", "Rain falls in about 5% of hours, mostly in July and August.")],
    "Humidity": [("humidity", "High in the monsoon and in winter fog, low in April and May.")],
    "UV index": [("uv", "Zero at night, with a noon peak that is highest in June.")],
    "Wind": [("wind", "Mostly light, and calmest in winter.")],
    "All metrics": [("autocorrelation", "How closely each value follows its own past."),
                    ("correlations", "How the metrics move together.")],
}


def use_streamlit_secrets():
    """On Streamlit Cloud the keys come from its secrets, on a PC from .env."""
    try:
        for name in ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT"):
            if name in st.secrets:
                os.environ[name] = st.secrets[name]
    except FileNotFoundError:
        pass


@st.cache_data(ttl="20min", show_spinner="Loading the latest data...")
def load(name, days=None, columns=None):
    """A table with times in UTC. Empty if nothing was saved yet."""
    since = None if days is None else (pd.Timestamp.now("UTC") - pd.Timedelta(days=days)).to_pydatetime()
    try:
        table = store.load(name, missing_ok=True, since=since, columns=columns)
    except Exception:
        store._project.cache_clear()  # the login can expire when the app runs for days
        table = store.load(name, missing_ok=True, since=since, columns=columns)
    return pd.DataFrame() if table is None else table.reset_index()


def local(times):
    """UTC times as Lahore wall clock time, for display."""
    times = pd.to_datetime(times, utc=True)
    zone = get_settings().city.timezone
    if isinstance(times, pd.Series):
        return times.dt.tz_convert(zone).dt.tz_localize(None)
    return times.tz_convert(zone).tz_localize(None)


def clock(time):
    return f"{local(time):%a %d %b, %I:%M %p}"


def label(feature):
    """pm2_5_lag24 -> PM2.5, 24 h ago"""
    base, detail = feature, ""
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


def style(fig, height=230):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), hovermode="x unified",
                      plot_bgcolor="white", paper_bgcolor="white", font=dict(color=INK),
                      legend=dict(orientation="h", y=1.18, x=0))
    fig.update_xaxes(showgrid=False, linecolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def show(fig, key):
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False})


def forecast_chart(metric, past, ahead):
    _, unit, decimals = METRICS[metric]
    scale = 100 if metric == "rain_probability" else 1
    hover = f"%{{y:.{decimals}f}} {unit}"
    fig = go.Figure()
    kind = {"mode": "markers", "marker": dict(size=7)} if metric == "wind_direction_deg" else {"mode": "lines"}
    if metric in past:
        fig.add_scatter(x=local(past["time"]), y=past[metric], name="Past 24 hours", hovertemplate=hover,
                        line=dict(color=GREY, width=2), **kind)
    fig.add_scatter(x=local(ahead["time"]), y=ahead["forecast"] * scale, name="Forecast", hovertemplate=hover,
                    line=dict(color=BLUE, width=2), **kind)
    if metric == "wind_direction_deg":
        fig.update_yaxes(tickvals=[0, 90, 180, 270, 360], ticktext=["N", "E", "S", "W", "N"], range=[-10, 370])
    elif metric in ("rain_probability", "humidity_pct"):
        fig.update_yaxes(range=[0, 102])
    elif metric in ("precipitation_mm", "uv_index"):
        fig.update_yaxes(range=[0, max(1, 1.1 * max(ahead["forecast"].max(), past[metric].max()))])
    elif metric != "temperature_c":
        fig.update_yaxes(rangemode="tozero")
    # the same hours in every chart, so they can be compared
    fig.update_xaxes(range=[local(past["time"].min()), local(ahead["time"].max())])
    return style(fig)


def aqi_level(value):
    return next(name for limit, name in AQI_LEVELS if round(value) <= limit)


def forecast_page():
    ledger = load("forecast_ledger", days=3)
    columns = [m for m in METRICS if m != "rain_probability"]
    past = load("weather_features", days=2, columns=columns)
    now = pd.Timestamp.now("UTC").floor("h")
    ahead = ledger[ledger["time"] > now] if len(ledger) else ledger
    if past.empty or ahead.empty:
        st.warning("There is no current forecast. The last update may have failed; please check back later.")
        return
    past = past[past["time"] > past["time"].max() - pd.Timedelta(hours=24)]
    latest = past.iloc[-1]

    st.caption(f"Conditions at {clock(latest['time'])}. Forecast made {clock(ledger['made_at'].max())}. "
               "All times are Lahore time.")
    aqi = ahead[ahead["metric"] == "aqi"].set_index("time")["forecast"]
    tiles = st.columns(6)
    tiles[0].metric("AQI now", f"{latest['aqi']:.0f}", help=aqi_level(latest["aqi"]))
    tiles[1].metric("Highest AQI ahead", f"{aqi.max():.0f}", help=f"{aqi_level(aqi.max())}, {clock(aqi.idxmax())}")
    tiles[2].metric("Temperature", f"{latest['temperature_c']:.0f} °C")
    tiles[3].metric("Humidity", f"{latest['humidity_pct']:.0f}%")
    tiles[4].metric("Wind", f"{latest['wind_speed_ms']:.1f} m/s")
    tiles[5].metric("UV index", f"{latest['uv_index']:.1f}")
    st.write(f"Air quality is **{aqi_level(latest['aqi']).lower()}** now. The forecast peaks at "
             f"**{aqi_level(aqi.max()).lower()}** on {clock(aqi.idxmax())}.")

    alerts = load("alerts")
    if len(alerts):
        active = alerts[pd.to_datetime(alerts["ends"], utc=True) >= now].sort_values("time")
        for _, alert in active.drop_duplicates("hazard", keep="last").iterrows():
            st.error(f"**{alert['level_name']} alert.** {alert['public']}", icon="⚠️")

    reports = load("weather_reports")
    if len(reports):
        report = reports.iloc[-1]
        with st.container(border=True):
            st.subheader(report["headline"])
            st.write(report["body"])
            st.caption(f"Written {clock(report['time'])} by the Weather Report Agent ({report['written_by']})")

    st.subheader("Next 24 hours")
    columns = st.columns(2)
    for i, (metric, (title, unit, _)) in enumerate(METRICS.items()):
        with columns[i % 2]:
            st.markdown(f"**{title}**" + (f" ({unit})" if unit else ""))
            show(forecast_chart(metric, past, ahead[ahead["metric"] == metric]), metric)
    with st.expander("Forecast as a table"):
        table = ahead.pivot(index="time", columns="metric", values="forecast")[list(METRICS)]
        table["rain_probability"] *= 100
        table.index = [clock(t) for t in table.index]
        st.dataframe(table.rename(columns={m: t + (f" ({u})" if u else "") for m, (t, u, _) in METRICS.items()})
                     .round(2))


def agents_page():
    calls, failures, alerts = load("agent_calls"), load("agent_failures"), load("alerts")
    ledger = load("forecast_ledger", days=3)
    tiles = st.columns(4)
    tiles[0].metric("Forecasts, last 3 days", f"{len(ledger):,}")
    tiles[1].metric("Alerts", len(alerts))
    tiles[2].metric("LLM calls", len(calls))
    tiles[3].metric("Failed calls", len(failures))

    st.subheader("Alerts")
    for _, alert in alerts[::-1].head(10).iterrows() if len(alerts) else []:
        with st.expander(f"{clock(alert['time'])}: {alert['facts']}"):
            st.write(f"**General public:** {alert['public']}")
            st.write(f"**Sensitive groups:** {alert['sensitive_groups']}")
            st.write(f"**Outdoor workers:** {alert['outdoor_workers']}")
            st.caption(f"Worded by {alert['written_by']}")
    if alerts.empty:
        st.info("No alerts so far.")

    st.subheader("Failed agent calls")
    if failures.empty:
        st.success("No call has failed so far.")
    else:
        # provider errors can name the account
        shown = failures[::-1].assign(error=failures["error"].str.replace(r"org_\w+", "org", regex=True).str[:200])
        st.dataframe(call_table(shown, ["error", "handled_by"]), hide_index=True)

    st.subheader("LLM calls")
    if len(calls):
        st.dataframe(call_table(calls[::-1].head(100), ["latency_ms"]), hide_index=True)


def call_table(calls, extra):
    table = calls[["time", "agent", "model", "attempt", "status", *extra]].copy()
    table["time"] = table["time"].map(clock)
    table["agent"] = table["agent"].replace(AGENTS)
    table.columns = [c.replace("_", " ").capitalize().replace("Latency ms", "Latency (ms)") for c in table.columns]
    return table


def drift_page():
    log = load("drift_log")
    if log.empty:
        st.info("No drift checks yet.")
        return
    latest = log[log["time"] == log["time"].max()].copy()
    events = log[log["drifted"]]
    tiles = st.columns(3)
    tiles[0].metric("Last check", clock(latest["time"].iloc[0]))
    tiles[1].metric("Checks logged", len(log))
    tiles[2].metric("Drift events", len(events))

    st.subheader("Drift events")
    if events.empty:
        st.success("No drift found so far.")
    else:
        st.dataframe(drift_table(events[::-1]), hide_index=True)

    st.subheader("Latest check")
    st.write("Each score as a share of its limit. Drift starts at 100%.")
    latest["share"] = 100 * latest["score"] / latest["threshold"]
    columns = st.columns(2)
    for column, kind, title in ((columns[0], "data", "Data drift: live inputs against training data"),
                                (columns[1], "model", "Model drift: recent errors against usual errors")):
        part = latest[latest["drift_type"] == kind].dropna(subset="share").sort_values("share")
        with column:
            st.markdown(f"**{title}**")
            if part.empty:
                st.info("Not enough finished forecasts yet.")
                continue
            fig = go.Figure(go.Bar(x=part["share"], y=part["metric"].map(drift_name), orientation="h",
                                   marker=dict(color=BLUE, cornerradius=4), width=0.6, customdata=part["detail"],
                                   hovertemplate="%{y}: %{x:.0f}% of the limit<br>%{customdata}<extra></extra>"))
            fig.add_vline(x=100, line=dict(color=INK, width=1, dash="dash"), annotation_text="limit",
                          annotation_position="top")
            fig = style(fig, 330).update_layout(hovermode="closest", margin_t=24)
            fig.update_xaxes(range=[0, max(115, part["share"].max() * 1.1)], ticksuffix="%", showgrid=True, gridcolor=GRID)
            fig.update_yaxes(showgrid=False)
            show(fig, f"drift_{kind}")
            if part["detail"].str.contains("too few").any():
                st.caption("Too few finished forecasts to judge yet, so these scores cannot raise an alarm.")
    with st.expander("All checks"):
        st.dataframe(drift_table(log[::-1]), hide_index=True)


def drift_name(metric):
    return METRICS[metric][0] if metric in METRICS else label(metric)


def drift_table(log):
    table = log[["time", "metric", "drift_type", "score", "threshold", "action", "detail"]].copy()
    table["time"], table["metric"] = table["time"].map(clock), table["metric"].map(drift_name)
    table = table.round({"score": 2, "threshold": 2})
    table.columns = [c.replace("_", " ").capitalize() for c in table.columns]
    return table


def explain_page():
    importance = load("feature_importance", days=8)
    if importance.empty:
        st.info("No explanations saved yet.")
        return
    importance = importance[importance["time"] == importance["time"].max()]
    metric = st.selectbox("Forecast to explain", list(METRICS), format_func=lambda m: METRICS[m][0])
    part = importance[importance["metric"] == metric].nlargest(10, "share").sort_values("share")
    model = {"lstm": "LSTM", "random_forest": "Random Forest", "ridge": "Ridge", "sarimax": "SARIMAX"}
    st.write(f"The ten inputs that move this forecast the most. Model: **{model[part['model'].iloc[0]]}**.")
    fig = go.Figure(go.Bar(x=100 * part["share"], y=part["feature"].map(label), orientation="h", width=0.6,
                           marker=dict(color=BLUE, cornerradius=4), hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig = style(fig, 400).update_layout(hovermode="closest")
    fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    show(fig, "shap")
    note = "SHAP does not support SARIMAX, so its shares come from the model's coefficients. " if metric == "wind_speed_ms" else ""
    st.caption(f"Share of the total SHAP effect, recalculated after each daily training run. {note}"
               f"Last update: {clock(importance['time'].max())}.")


def eda_page():
    st.write("Two years of hourly Lahore data, from December 2024. The full analysis is in the notebook on GitHub.")
    choice = st.selectbox("Metric", list(EDA))
    for name, text in EDA[choice]:
        st.markdown(f"**{text}**")
        st.image(ROOT / "notebooks" / "figures" / f"{name}.png")


PAGES = {"Forecast": forecast_page, "Agent activity": agents_page, "Drift": drift_page,
         "Explanations": explain_page, "Data analysis": eda_page}

st.set_page_config(page_title="AgentWeather Lahore", page_icon="🌤️", layout="wide")
use_streamlit_secrets()
st.title("AgentWeather: Lahore")
page = st.segmented_control("Section", list(PAGES), default="Forecast", key="section",
                            label_visibility="collapsed") or "Forecast"
try:
    PAGES[page]()
except Exception as exc:
    print(f"{page}: {type(exc).__name__}: {exc}", file=sys.stderr)
    st.error("The data could not be loaded right now. Please try again in a few minutes.")
