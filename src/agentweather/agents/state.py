"""What the agents share during one run. What must survive between runs lives in Hopsworks."""

import operator
from typing import Annotated, Any, TypedDict

import pandas as pd


class State(TypedDict, total=False):
    features: pd.DataFrame    # hourly feature table, newest row last
    forecaster: Any           # the model bundle in use
    model_version: int
    ledger: pd.DataFrame      # every forecast made before this run, None on the first run
    forecast: pd.DataFrame    # next 24 hours, one row per hour and metric
    new_rows: pd.DataFrame    # the part of `forecast` that is not in the ledger yet
    now: pd.Timestamp         # only set in tests
    alert_log: pd.DataFrame   # alerts from earlier runs, None on the first run
    hazards: list             # everything the rules found in the next 24 hours
    new_alerts: pd.DataFrame  # the hazards that were announced in this run
    report_log: pd.DataFrame  # earlier weather reports, None on the first run
    new_report: pd.DataFrame  # one row, or empty if today's report is already written
    drift_log: pd.DataFrame   # earlier drift checks, None on the first run
    drift: pd.DataFrame       # this run's drift checks, empty if checked recently
    calls: Annotated[list, operator.add]  # every LLM call, collected from all agents
