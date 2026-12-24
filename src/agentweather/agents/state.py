"""What the agents share during one run. What must survive between runs lives in Hopsworks."""

from typing import Any, TypedDict

import pandas as pd


class State(TypedDict, total=False):
    features: pd.DataFrame    # hourly feature table, newest row last
    forecaster: Any           # the model bundle in use
    model_version: int
    ledger: pd.DataFrame      # every forecast made before this run, None on the first run
    forecast: pd.DataFrame    # next 24 hours, one row per hour and metric
    new_rows: pd.DataFrame    # the part of `forecast` that is not in the ledger yet
