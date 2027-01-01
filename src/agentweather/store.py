"""Reading and writing tables in the Hopsworks Feature Store.

Writing needs the hops-deltalake package, which exists for Linux and Mac only. On Windows
run the scripts from WSL. Reading works everywhere.
"""

import logging
import time
from contextlib import contextmanager
from functools import lru_cache

import pandas as pd

from .config import get_settings

log = logging.getLogger(__name__)

# table name -> (primary key, description). time_id is the hour as a whole number.
TABLES = {
    "raw_observations": (["time_id", "source"], "Hourly readings as each API returned them"),
    "weather_features": (["time_id"], "Cleaned hourly features with 24 hour ahead targets"),
    "weather_outlook": (["time_id"], "Weather for each hour as forecast one day before it"),
    "forecast_ledger": (["time_id", "metric"], "Every forecast made; time is the hour being forecast"),
    "feature_importance": (["time_id", "metric", "feature"], "SHAP importance of the inputs of the model in use"),
    "alerts": (["time_id", "hazard"], "Hazard alerts with a message for each audience"),
    "weather_reports": (["time_id"], "News-style weather reports"),
    "drift_log": (["time_id", "metric", "drift_type"], "Drift checks: score, threshold and action"),
    "agent_calls": (["call_id"], "Every LLM call: prompt, response, latency and status"),
    "agent_failures": (["call_id"], "LLM calls that failed and what was used instead"),
}


@lru_cache(maxsize=1)
def _project():
    import hopsworks

    settings = get_settings()
    return hopsworks.login(
        project=settings.secret("HOPSWORKS_PROJECT"),
        api_key_value=settings.secret("HOPSWORKS_API_KEY"),
    )


def _retry(action, what, attempts=3):
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception as exc:
            if attempt == attempts:
                raise
            log.warning("%s failed (%s), trying again", what, type(exc).__name__)
            time.sleep(10 * attempt)


def _version():
    return get_settings().section("hopsworks")["feature_group_version"]


def _table(name):
    key, description = TABLES[name]
    return _project().get_feature_store().get_or_create_feature_group(
        name=name,
        version=_version(),
        description=description,
        primary_key=key,
        event_time="time",
        time_travel_format="DELTA",
        statistics_config=False,
    )


@contextmanager
def _short_history(created):
    """Let Hopsworks read only the newest commits of a table while it saves.

    After each save it reads the whole commit history, one file at a time, to find the
    newest and the oldest commit. That takes about a second per earlier save, so it grew to
    minutes per table. The creation time of the table stands in for the oldest commit.
    """
    try:
        from deltalake import DeltaTable
    except ImportError:  # not on Windows, where saving is not possible anyway
        yield
        return
    full = DeltaTable.history
    first = {"version": -1, "operation": "WRITE", "operationMetrics": {},
             "timestamp": int(pd.Timestamp(created).timestamp() * 1000)}
    DeltaTable.history = lambda table, limit=None: full(table, limit or 5) + ([] if limit else [first])
    try:
        yield
    finally:
        DeltaTable.history = full


def _insert(name, df):
    table = _table(name)
    if table.id is None:  # a new table, its first save creates it
        table.insert(df, wait=True)
        return
    with _short_history(table.created):
        table.insert(df, wait=True)


def save(name, df):
    """Insert rows. Rows with the same key are replaced, so reruns are safe."""
    if df.index.name == "time":
        df = df.reset_index()
    df = df.assign(
        time=df["time"].astype("datetime64[us, UTC]"),
        time_id=df["time"].map(lambda t: int(t.timestamp()) // 3600).astype("int64"),
    )
    df = df.astype({c: "int64" for c in df.select_dtypes("int32").columns})
    _retry(lambda: _insert(name, df), f"saving {name}")
    log.info("saved %d rows to %s", len(df), name)


def load(name, missing_ok=False, since=None, columns=None):
    """A table ordered by time, optionally only rows after `since` and some of the columns.

    With `missing_ok`, None if nothing was saved yet.
    """
    store = _project().get_feature_store()
    if missing_ok:
        # a failed first save can leave a table with no data behind, and reading that is an error
        found = [g for g in store.get_feature_groups(name) or [] if g.version == _version()]
        if not found or not found[0].commit_details(limit=1):
            return None

    def read():
        group = store.get_feature_group(name, version=_version())
        query = group.select(["time", "time_id", *columns]) if columns else group.select_all()
        return (query if since is None else query.filter(group["time"] >= since)).read()

    df = _retry(read, f"reading {name}")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.sort_values("time").drop(columns="time_id").set_index("time")
