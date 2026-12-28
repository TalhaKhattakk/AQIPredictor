"""Fixed hazard rules for the six metrics, and the texts used when no LLM is available.

The rules alone decide whether there is an alert and how serious it is. Sources:
AQI: US EPA categories. UV: WHO index bands. Wind: Beaufort scale (6, 8, 10).
Rain: AMS hourly intensity classes. Heat and cold: close to the heat wave and cold wave
limits used for the plains of Pakistan and India. Humidity: fog risk and very dry air.

Forecasts stay closer to the average than real weather, so the limits for rain and fog are lower
than the event itself. They were chosen on forecasts for December 2025 to August 2026: at a 20%
chance in some hour it rained on 45 of 50 days, and at 93% humidity 95% was reached on 57 of 61.
"""

from dataclasses import dataclass

import pandas as pd

LEVELS = {1: "Caution", 2: "Warning", 3: "Severe", 4: "Extreme"}
AUDIENCES = ["public", "sensitive_groups", "outdoor_workers"]


@dataclass(frozen=True)
class Rule:
    hazard: str
    metric: str
    title: str
    unit: str
    limits: tuple        # value where level 1, 2, ... starts
    below: bool = False  # True when low values are the danger

    def level(self, value):
        if pd.isna(value):
            return 0
        return sum(value <= limit if self.below else value >= limit for limit in self.limits)


RULES = [
    Rule("air_quality", "aqi", "Unhealthy air", "AQI", (101, 151, 201, 301)),
    Rule("heat", "temperature_c", "High heat", "°C", (35, 40, 45)),
    Rule("cold", "temperature_c", "Cold", "°C", (6, 4, 2), below=True),
    Rule("heavy_rain", "precipitation_mm", "Heavy rain", "mm per hour", (2.5, 7.6, 50)),
    Rule("rain_likely", "rain_probability", "Rain possible", "% chance", (0.2,)),
    Rule("fog_risk", "humidity_pct", "Very humid air, fog possible", "% humidity", (93,)),
    Rule("dry_air", "humidity_pct", "Very dry air", "% humidity", (15,), below=True),
    Rule("uv", "uv_index", "Strong sun", "UV index", (6, 8, 11)),
    Rule("wind", "wind_speed_ms", "Strong wind", "m/s", (10.8, 17.2, 24.5)),
]
BY_HAZARD = {rule.hazard: rule for rule in RULES}

# hazard -> audience -> advice; air quality has its own text per level
ADVICE = {
    "air_quality": {
        1: {"public": "Most people can go out as usual.",
            "sensitive_groups": "Children, older people and people with asthma or heart disease should cut down on long or hard activity outdoors.",
            "outdoor_workers": "Work as normal, but take a break if you cough or feel short of breath."},
        2: {"public": "Cut down on long or hard activity outdoors.",
            "sensitive_groups": "Avoid long or hard activity outdoors and keep your medicine close.",
            "outdoor_workers": "Wear an N95 mask and take more breaks indoors."},
        3: {"public": "Avoid hard activity outdoors, keep windows closed and wear an N95 mask outside.",
            "sensitive_groups": "Stay indoors with the windows closed. Get medical help if breathing becomes difficult.",
            "outdoor_workers": "Wear an N95 mask, put off heavy work and take breaks indoors every hour."},
        4: {"public": "Stay indoors with the windows closed. Wear an N95 mask if you must go out.",
            "sensitive_groups": "Do not go outdoors. Get medical help quickly for chest pain or difficult breathing.",
            "outdoor_workers": "Stop outdoor work where possible. If it cannot wait, wear an N95 mask and keep it short."},
    },
    "heat": {"public": "Drink water often and stay out of the sun in the hottest hours.",
             "sensitive_groups": "Stay in a cool room and have someone check on older people and small children.",
             "outdoor_workers": "Move heavy work to the early morning, rest in the shade and drink water every 20 minutes."},
    "cold": {"public": "Dress in warm layers. Never run a gas heater or coal fire in a closed room.",
             "sensitive_groups": "Keep babies and older people warm and indoors at night.",
             "outdoor_workers": "Wear warm, dry layers and gloves, and take breaks somewhere warm."},
    "heavy_rain": {"public": "Avoid flooded streets and underpasses, and allow more time to travel.",
                   "sensitive_groups": "Stay indoors and avoid travel during the heaviest rain.",
                   "outdoor_workers": "Stop work near open drains, electric wires and high places."},
    "rain_likely": {"public": "Take an umbrella and allow more time to travel.",
                    "sensitive_groups": "Watch for slippery ground when you go out.",
                    "outdoor_workers": "Cover tools and electrical equipment and wear shoes with good grip."},
    "fog_risk": {"public": "Fog is possible. Drive slowly with low beams and keep your distance.",
                 "sensitive_groups": "Avoid early morning trips, as damp air and smog can make breathing harder.",
                 "outdoor_workers": "Wear bright clothing near roads and take care with vehicles."},
    "dry_air": {"public": "Drink enough water and watch for dust.",
                "sensitive_groups": "People with asthma should avoid dusty places.",
                "outdoor_workers": "Drink water often and cover your nose and mouth in dust."},
    "uv": {"public": "Use sunscreen, a hat and sunglasses, and stay in the shade around midday.",
           "sensitive_groups": "Keep children and people with sensitive skin out of the midday sun.",
           "outdoor_workers": "Cover your skin, wear a hat and work in the shade around midday."},
    "wind": {"public": "Secure loose items and stay away from trees, signs and power lines.",
             "sensitive_groups": "Stay indoors while the wind is strongest.",
             "outdoor_workers": "Stop work on roofs, ladders and scaffolding."},
}


def find_hazards(forecast):
    """One entry per hazard: its highest level, when that level is reached, and the peak.

    `hours` counts every hour with any level, `starts` and `ends` only the highest one.
    """
    found = []
    for rule in RULES:
        values = forecast[forecast["metric"] == rule.metric].set_index("time")["forecast"].sort_index()
        levels = values.map(rule.level)
        hit = levels[levels > 0]
        if hit.empty:
            continue
        inside = values.loc[hit.index]
        worst = hit[hit == hit.max()]
        peak_time = inside.idxmin() if rule.below else inside.idxmax()
        found.append({"hazard": rule.hazard, "metric": rule.metric, "level": int(hit.max()),
                      "level_name": LEVELS[int(hit.max())], "peak_value": float(values[peak_time]),
                      "peak_time": peak_time, "starts": worst.index[0], "ends": worst.index[-1],
                      "hours": len(hit), "hours_at_level": len(worst)})
    return sorted(found, key=lambda h: -h["level"])


def _clock(moment, timezone):
    return moment.tz_convert(timezone).strftime("%A %I %p").replace(" 0", " ")


def describe(hazard, timezone):
    """The facts of one hazard in a sentence, with local times."""
    rule = BY_HAZARD[hazard["hazard"]]
    value = hazard["peak_value"] * (100 if rule.metric == "rain_probability" else 1)
    decimals = 0 if rule.metric in ("aqi", "rain_probability", "humidity_pct") else 1
    number = f"{value:.{decimals}f}"
    peak = f"AQI {number}" if rule.unit == "AQI" else f"UV index {number}" if rule.unit == "UV index" \
        else f"{number}{rule.unit}" if rule.unit[0] in "%°" else f"{number} {rule.unit}"
    start, end = _clock(hazard["starts"], timezone), _clock(hazard["ends"], timezone)
    when = f"around {start}" if start == end else f"between {start} and {end}"
    worst = "lowest" if rule.below else "peak"
    text = (f"{hazard['level_name']}: {rule.title.lower()} {when}, "
            f"{worst} {peak} at {_clock(hazard['peak_time'], timezone)}.")
    if hazard["hours"] > hazard["hours_at_level"]:
        text += f" A lower alert level applies to {hazard['hours'] - hazard['hours_at_level']} other hours."
    return text


def fallback_text(hazard, timezone):
    advice = ADVICE[hazard["hazard"]]
    advice = advice.get(hazard["level"], advice)
    return {who: f"{describe(hazard, timezone)} {advice[who]}" for who in AUDIENCES}
