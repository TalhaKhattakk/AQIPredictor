import numpy as np
import pandas as pd
import pytest

from agentweather import features


@pytest.fixture(scope="session")
def table():
    idx = pd.date_range("2026-01-01", periods=24 * 60, freq="h", tz="UTC", name="time")
    rng = np.random.default_rng(0)
    raw = pd.DataFrame(rng.uniform(1, 50, (len(idx), len(features.BASE))), index=idx, columns=features.BASE)
    raw["precipitation_mm"] = np.where(rng.random(len(idx)) < 0.2, 1.0, 0.0)
    raw["wind_direction_deg"] = rng.uniform(0, 360, len(idx))
    return features.build([raw], idx[0], idx[-1], "Asia/Karachi")
