import time

import requests


class SourceError(RuntimeError):
    """An API could not give us usable data."""


def get_json(url, params=None, retries=3, timeout=30):
    """GET with retries. Errors never include the query string, since it can hold an API key."""
    reason = "unknown error"
    for attempt in range(retries):
        if attempt:
            time.sleep(2**attempt)
        try:
            response = requests.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:
            reason = type(exc).__name__
            continue
        if response.ok:
            try:
                return response.json()
            except ValueError:
                reason = "response was not JSON"
                continue
        reason = f"HTTP {response.status_code}"
        if response.status_code < 500 and response.status_code != 429:
            break
    raise SourceError(f"{url}: {reason}")
