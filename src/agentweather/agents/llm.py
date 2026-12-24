"""Calling the LLM. Every attempt is logged, and a failure never stops the run.

Order: main model, then the backup model. If both fail, `ask` returns None and the agent
uses its own fixed text.
"""

import logging
import time
import uuid

import pandas as pd

from ..config import get_settings

log = logging.getLogger(__name__)


def _groq(model, system, user, as_json, timeout):
    from groq import Groq

    client = Groq(api_key=get_settings().secret("GROQ_API_KEY"), timeout=timeout, max_retries=0)
    extra = {"response_format": {"type": "json_object"}} if as_json else {}
    reply = client.chat.completions.create(
        model=model, temperature=0.3, max_completion_tokens=3000, reasoning_effort="low",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **extra)
    return reply.choices[0].message.content or ""


def failures(calls):
    """Rows for the failure log: each failed call and what was used in the end."""
    rows = []
    for call in calls:
        if call["status"] == "ok":
            continue
        rescue = [c["model"] for c in calls if c["agent"] == call["agent"] and c["status"] == "ok"]
        rows.append({k: call[k] for k in ("time", "call_id", "agent", "model", "attempt", "status", "error", "latency_ms")}
                    | {"handled_by": rescue[-1] if rescue else "template"})
    return pd.DataFrame(rows)


def ask(agent, system, user, check, as_json=False, send=None, pause=2.0):
    """Return (result, model, calls). `check` turns the reply into the result or raises ValueError."""
    settings = get_settings().section("llm")
    send = send or _groq
    calls = []
    for model in (settings["primary_model"], settings["backup_model"]):
        for attempt in range(1, settings["max_retries"] + 1):
            started, reply, result, error, status = time.time(), "", None, "", "ok"
            try:
                reply = send(model, system, user, as_json, settings["timeout_s"])
                result = check(reply)
            except ValueError as exc:  # it answered, but the answer cannot be used
                status, error = "invalid", str(exc)
            except Exception as exc:
                status, error = "error", f"{type(exc).__name__}: {exc}"
            calls.append({
                "time": pd.Timestamp.now(tz="UTC").floor("ms"), "call_id": uuid.uuid4().hex, "agent": agent,
                "model": model, "attempt": attempt, "status": status, "error": error[:500],
                "latency_ms": int((time.time() - started) * 1000),
                "prompt": f"{system}\n\n{user}", "response": reply,
            })
            if status == "ok":
                return result, model, calls
            log.warning("%s: %s attempt %d failed (%s): %s", agent, model, attempt, status, error[:200])
            time.sleep(pause)
    return None, None, calls
