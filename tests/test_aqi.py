import numpy as np
import pandas as pd
import pytest

from agentweather.aqi import PM10, PM25, compute_aqi, nowcast, sub_index


@pytest.mark.parametrize("conc, expected", [
    (0, 0), (9.0, 50), (9.1, 51), (35.4, 100), (35.49, 100), (35.5, 101),
    (55.4, 150), (125.4, 200), (225.4, 300), (325.4, 500), (900, 500),
])
def test_pm25_breakpoints(conc, expected):
    assert sub_index(conc, PM25, 1) == expected


@pytest.mark.parametrize("conc, expected", [(54.9, 50), (154, 100), (254, 150), (604, 500)])
def test_pm10_breakpoints(conc, expected):
    assert sub_index(conc, PM10, 0) == expected


def test_missing_is_nan():
    assert np.isnan(sub_index(np.nan, PM25, 1))


def test_nowcast_constant_and_weighting():
    assert nowcast(pd.Series([40.0] * 12)).iloc[-1] == pytest.approx(40)
    # 10 for 11 hours then 100: weight factor 0.5, so the new hour counts for about half
    assert nowcast(pd.Series([10.0] * 11 + [100.0])).iloc[-1] == pytest.approx(55, abs=0.1)


def test_nowcast_needs_two_of_last_three_hours():
    assert np.isnan(nowcast(pd.Series([10.0] * 10 + [np.nan, np.nan])).iloc[-1])


def test_worst_pollutant_wins():
    aqi = compute_aqi(pd.Series([5.0] * 12), pd.Series([300.0] * 12))
    assert 150 < aqi.iloc[-1] <= 200
