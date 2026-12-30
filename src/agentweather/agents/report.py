"""Weather Report Agent: one news-style report a day, and another after each new alert."""

import json
import logging
import re

import numpy as np
import pandas as pd

from ..config import get_settings
from . import llm, rules

log = logging.getLogger(__name__)

DAY_STARTS = pd.Timedelta(hours=5)  # local time from which the new day's report is due
RAIN_EXPECTED = rules.BY_HAZARD["rain_likely"].limits[0]  # below this chance the hour counts as dry
WORDS = (60, 230)
COLUMNS = ["time", "reason", "headline", "body", "facts", "written_by"]
COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
AQI_NAMES = [(50, "good"), (100, "moderate"), (150, "unhealthy for sensitive groups"), (200, "unhealthy"),
             (300, "very unhealthy"), (float("inf"), "hazardous")]
# every metric must be covered; any one of the words is enough
TOPICS = {"air quality": ["aqi", "air quality"], "temperature": ["°c", "temperature", "degrees"],
          "rain": ["rain", "dry"], "humidity": ["humid"], "UV": ["uv"], "wind": ["wind", "breeze"]}

SYSTEM = """You are a weather presenter writing the daily report for {city}, in the style of a short newspaper weather column.
You get facts about the next 24 hours and any alerts. Write a headline and a report in two or three short paragraphs.
Rules: 100 to 180 words. Plain English, friendly but factual.
If there are alerts, open with the first one: name its level with the exact word given (Caution, Warning, Severe or Extreme), say when it applies and what people should do, without softening it.
Then cover every one of these: air quality, temperature, rain, humidity, UV index and wind.
The two AQI values are the lowest and the highest of the period, so it never gets better or worse than them. A category in brackets, such as (unhealthy), belongs only to the value before it. If you name a category, use the one given for that value.
Copy numbers and times exactly from the facts and do not use any other numbers. N95 is allowed. Do not invent places, events, causes or comparisons with other days.
Answer only with JSON: {{"headline": "at most 12 words", "body": "paragraphs separated by \\n\\n"}}"""


def _aqi_name(value):
    return next(name for limit, name in AQI_NAMES if round(value) <= limit)


def check_aqi_names(text, allowed):
    """ValueError if a sentence about AQI gives a value the wrong health category."""
    order = [name for _, name in AQI_NAMES]
    known = {int(n) for n in re.findall(r"(\d+) \(", allowed) + re.findall(r"AQI (\d+)", allowed)}
    if not known:
        return
    lowest, highest = order.index(_aqi_name(min(known))), order.index(_aqi_name(max(known)))
    # longest names first, so that "very unhealthy" is not read as "unhealthy"
    names = "|".join(sorted(order, key=len, reverse=True))
    for sentence in re.split(r"(?<=[.!?])\s+", text.lower()):
        if "aqi" not in sentence and "air quality" not in sentence:
            continue
        for value, name in re.findall(rf"(\d+) \(({names})\)", sentence):
            if name != _aqi_name(int(value)):
                raise ValueError(f"AQI {value} is {_aqi_name(int(value))}, not {name}")
        # "unhealthy air" is the name of the alert, not a category
        found = [order.index(n) for n in re.findall(rf"\b({names})\b(?! air\b)", sentence)]
        values = [v for v in known if re.search(rf"(?<![\d.]){v}(?![\d%°]|\.\d)", sentence)]
        for n in found:
            if not lowest <= n <= highest:
                raise ValueError(f"AQI is never {order[n]} in the facts")
        if found and values and max(found) < order.index(_aqi_name(max(values))):
            raise ValueError(f"AQI {max(values)} is {_aqi_name(max(values))}, not {order[max(found)]}")


def _wind_from(speed, direction):
    """Main direction of the day, stronger wind counts more."""
    angle = np.deg2rad(direction)
    mean = np.rad2deg(np.arctan2((speed * np.sin(angle)).sum(), (speed * np.cos(angle)).sum()))
    return COMPASS[int(round((mean % 360) / 45)) % 8]


def summarise(forecast, timezone):
    """The next 24 hours in one sentence per metric, with local times."""
    table = forecast.pivot(index="time", columns="metric", values="forecast").sort_index()

    def at(name, pick):
        return rules._clock(getattr(table[name], pick)(), timezone)

    aqi, temp, humid = table["aqi"], table["temperature_c"], table["humidity_pct"]
    chance, uv, wind = table["rain_probability"], table["uv_index"], table["wind_speed_ms"]
    wet = chance >= RAIN_EXPECTED
    facts = {
        "air_quality": f"AQI between {aqi.min():.0f} ({_aqi_name(aqi.min())}) at {at('aqi', 'idxmin')} "
                       f"and {aqi.max():.0f} ({_aqi_name(aqi.max())}) at {at('aqi', 'idxmax')}.",
        "temperature": f"Low of {temp.min():.0f}°C at {at('temperature_c', 'idxmin')} "
                       f"and high of {temp.max():.0f}°C at {at('temperature_c', 'idxmax')}.",
        "rain": f"Highest chance of rain {100 * chance.max():.0f}% at {at('rain_probability', 'idxmax')}, "
                + (f"about {table.loc[wet, 'precipitation_mm'].sum():.1f} mm in total." if wet.any()
                   else "so it should stay dry."),
        "humidity": f"Humidity between {humid.min():.0f}% and {humid.max():.0f}%.",
        "uv": f"UV index up to {uv.max():.0f} at {at('uv_index', 'idxmax')}." if uv.max() >= 0.5
              else "UV index close to 0.",
        "wind": f"Wind up to {wind.max():.1f} m/s, mostly from the {_wind_from(wind, table['wind_direction_deg'])}.",
    }
    return facts


def fallback_report(facts, hazards, city):
    if hazards:
        worst = hazards[0]
        headline = f"{worst['level_name']} alert for {city.name}: {rules.BY_HAZARD[worst['hazard']].title.lower()}"
        advice = rules.fallback_text(worst, city.timezone)["public"]
    else:
        headline, advice = f"{city.name}: no weather alerts for the next 24 hours", "There are no alerts."
    return {"headline": headline, "body": f"{advice}\n\n{' '.join(facts.values())}"}


def check_reply(reply, allowed, hazards):
    """The report as a dict, or ValueError if it is incomplete or made up."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError as exc:
        raise ValueError(f"not JSON: {exc}") from exc
    headline, body = (data.get("headline"), data.get("body")) if isinstance(data, dict) else (None, None)
    if not isinstance(headline, str) or not isinstance(body, str) or not headline.strip():
        raise ValueError("headline or body missing")
    words = len(body.split())
    if not WORDS[0] <= words <= WORDS[1]:
        raise ValueError(f"body has {words} words")
    text = f"{headline} {body}".lower()
    missing = [topic for topic, names in TOPICS.items() if not any(name in text for name in names)]
    if missing:
        raise ValueError(f"not covered: {', '.join(missing)}")
    if hazards and hazards[0]["level_name"].lower() not in text:
        raise ValueError(f"alert level {hazards[0]['level_name']} not mentioned")
    extra = llm.numbers(text) - llm.numbers(allowed) - {24.0}
    if extra:
        raise ValueError(f"numbers not in the facts: {sorted(extra)}")
    check_aqi_names(f"{headline}. {body}", allowed)
    return {"headline": headline.strip(), "body": body.strip()}


def reason_to_write(state, now, timezone):
    if len(state["new_alerts"]):
        return "new alert"
    past = state.get("report_log")
    local = now.tz_convert(timezone)
    due = local.normalize() + DAY_STARTS
    if local < due:
        due -= pd.Timedelta(days=1)
    if past is None or past.empty or pd.to_datetime(past["time"], utc=True).max() < due:
        return "daily"
    return None


def run(state, send=None, pause=2.0):
    now = state.get("now") or pd.Timestamp.now(tz="UTC").floor("s")
    city = get_settings().city
    ahead = state["forecast"][state["forecast"]["time"] >= now.floor("h")]
    reason = reason_to_write(state, now, city.timezone)
    if reason is None or ahead.empty:
        log.info("report agent: %s", "today's report is already there" if reason is None
                 else "no forecast for the coming hours, the data is too old")
        return {"new_report": pd.DataFrame(columns=COLUMNS), "calls": []}

    hazards = state["hazards"]
    facts = summarise(ahead, city.timezone)
    alerts = [{"facts": rules.describe(h, city.timezone),
               "advice": rules.fallback_text(h, city.timezone)["public"].removeprefix(
                   rules.describe(h, city.timezone)).strip()} for h in hazards]
    request = json.dumps({"next_24_hours": facts, "alerts": alerts}, ensure_ascii=False, indent=1)
    text, model, calls = llm.ask("weather_report_agent", SYSTEM.format(city=city.name), request,
                                 lambda reply: check_reply(reply, request, hazards),
                                 as_json=True, send=send, pause=pause)
    log.info("report agent: wrote a report (%s, %s)", reason, model or "template")
    row = {"time": now, "reason": reason, **(text or fallback_report(facts, hazards, city)),
           "facts": request, "written_by": model or "template"}
    return {"new_report": pd.DataFrame([row])[COLUMNS], "calls": calls}
