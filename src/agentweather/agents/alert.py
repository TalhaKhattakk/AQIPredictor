"""Alert Agent: fixed rules find the hazards, an LLM words the warnings for three audiences."""

import json
import logging
import re

import pandas as pd

from ..config import get_settings
from . import llm, rules

log = logging.getLogger(__name__)

REPEAT = pd.Timedelta(hours=12)  # a hazard that goes on is announced again after this long
MAX_LENGTH = 400
COLUMNS = ["time", "hazard", "metric", "level", "level_name", "peak_value", "peak_time", "starts", "ends",
           "hours", "hours_at_level", "facts", *rules.AUDIENCES, "written_by"]

SYSTEM = """You write short public safety warnings for people in {city}.
You get a list of hazards with their level and facts. The levels are final: do not change, soften or question them.
For each hazard write one message for each audience:
- public: everyone
- sensitive_groups: children, older people, pregnant women, people with asthma or heart disease
- outdoor_workers: labourers, traffic police, delivery riders
Rules: at most 45 words per message. Plain English, calm and direct. Start with what is happening, then say what to do.
Copy numbers and times exactly from the facts and do not use any other numbers. N95 is allowed. Follow the given advice; do not add medicines or treatments.
Answer only with JSON: {{"<hazard>": {{"public": "...", "sensitive_groups": "...", "outdoor_workers": "..."}}}}"""


def _numbers(text):
    text = re.sub(r"\b(K?N95|FFP[23]|PM ?2\.5|PM ?10)\b", "", text, flags=re.I)
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}


def check_reply(reply, facts):
    """The messages as a dict, or ValueError if anything is missing or made up."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError as exc:
        raise ValueError(f"not JSON: {exc}") from exc
    result = {}
    for hazard, allowed in facts.items():
        messages = data.get(hazard) if isinstance(data, dict) else None
        if not isinstance(messages, dict):
            raise ValueError(f"no messages for {hazard}")
        result[hazard] = {}
        for who in rules.AUDIENCES:
            text = messages.get(who)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"no text for {hazard}/{who}")
            if len(text) > MAX_LENGTH:
                raise ValueError(f"text for {hazard}/{who} is too long ({len(text)} characters)")
            extra = _numbers(text) - _numbers(allowed)
            if extra:
                raise ValueError(f"numbers not in the facts for {hazard}/{who}: {sorted(extra)}")
            result[hazard][who] = text.strip()
    return result


def is_new(hazard, log_table, now):
    """New if it was not announced in the last 12 hours, or has become more serious since."""
    if log_table is None or log_table.empty:
        return True
    past = log_table[log_table["hazard"] == hazard["hazard"]]
    recent = past[pd.to_datetime(past["time"], utc=True) > now - REPEAT]
    return recent.empty or hazard["level"] > recent["level"].max()


def run(state, send=None, pause=2.0):
    now = state.get("now") or pd.Timestamp.now(tz="UTC").floor("s")
    city = get_settings().city
    ahead = state["forecast"][state["forecast"]["time"] >= now.floor("h")]
    hazards = rules.find_hazards(ahead)
    new = [h for h in hazards if is_new(h, state.get("alert_log"), now)]
    log.info("alert agent: %d hazards, %d new", len(hazards), len(new))
    if not new:
        return {"hazards": hazards, "new_alerts": pd.DataFrame(columns=COLUMNS), "calls": []}

    facts = {h["hazard"]: rules.describe(h, city.timezone) for h in new}
    spare = {h["hazard"]: rules.fallback_text(h, city.timezone) for h in new}
    advice = {name: {who: text.removeprefix(facts[name]).strip() for who, text in texts.items()}
              for name, texts in spare.items()}
    # numbers in our own advice ("every 20 minutes") may be repeated by the LLM
    allowed = {name: " ".join([facts[name], *advice[name].values()]) for name in facts}
    request = json.dumps({n: {"facts": facts[n], "advice": advice[n]} for n in facts}, ensure_ascii=False, indent=1)
    texts, model, calls = llm.ask("alert_agent", SYSTEM.format(city=city.name), request,
                                  lambda reply: check_reply(reply, allowed), as_json=True, send=send, pause=pause)
    rows = [{**h, "time": now, "facts": facts[h["hazard"]], **(texts or spare)[h["hazard"]],
             "written_by": model or "template"} for h in new]
    return {"hazards": hazards, "new_alerts": pd.DataFrame(rows)[COLUMNS], "calls": calls}
