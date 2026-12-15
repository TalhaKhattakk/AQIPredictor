import numpy as np
import pandas as pd
import pytest

from agentweather import features as f


def make_raw(hours=96):
    idx = pd.date_range("2026-01-01", periods=hours, freq="h", tz="UTC", name="time")
    n = np.arange(hours, dtype=float)
    df = pd.DataFrame({c: n + 1 for c in f.BASE}, index=idx)
    df["wind_direction_deg"] = n % 360
    return df


def build(*frames):
    idx = frames[0].index
    return f.build(frames, idx[0], idx[-1], "Asia/Karachi")


def test_fuse_respects_priority():
    first, second = make_raw(5), make_raw(5) * 10
    first.iloc[2, 0] = np.nan
    fused = f.fuse([first, second], first.index[0], first.index[-1])
    assert fused.iloc[1, 0] == first.iloc[1, 0]
    assert fused.iloc[2, 0] == second.iloc[2, 0]


def test_short_gap_uses_last_value_and_long_gap_uses_yesterday():
    raw = make_raw(72)
    raw.loc[raw.index[30:32], "temperature_c"] = np.nan
    raw.loc[raw.index[40:50], "temperature_c"] = np.nan
    out = f.impute(raw)
    assert (out["temperature_c"].iloc[30:32] == raw["temperature_c"].iloc[29]).all()
    assert out["temperature_c"].iloc[45] == raw["temperature_c"].iloc[21]
    assert out["imputed_temperature_c"].sum() == 12
    assert not out[f.BASE].isna().any().any()


def test_filling_does_not_depend_on_how_long_the_gap_turns_out_to_be():
    raw = make_raw(72)
    raw.loc[raw.index[40:50], "temperature_c"] = np.nan
    live = f.impute(raw.iloc[:42])  # what an hourly run would have seen
    later = f.impute(raw).iloc[:42]
    pd.testing.assert_frame_equal(live, later)


def test_target_is_value_24_hours_later():
    df = build(make_raw())
    t = df.index[0]
    assert df.loc[t, "target_temperature_c"] == df.loc[t + pd.Timedelta(hours=24), "temperature_c"]
    assert df["target_temperature_c"].tail(24).isna().all()
    assert df["target_rain"].tail(24).isna().all()
    assert df["target_temperature_c"].iloc[:-24].notna().all()


def test_imputed_values_are_not_targets():
    raw = make_raw()
    raw.loc[raw.index[60], "temperature_c"] = np.nan
    assert np.isnan(build(raw).loc[raw.index[36], "target_temperature_c"])


def test_features_do_not_see_the_future():
    raw = make_raw()
    raw.loc[raw.index[55:58], "humidity_pct"] = np.nan
    changed = raw.copy()
    changed.iloc[70:] = 999.0
    a, b = build(raw), build(changed)
    cols = f.feature_columns(a)
    upto = raw.index[69]
    pd.testing.assert_frame_equal(a.loc[:upto, cols], b.loc[:upto, cols])


@pytest.mark.parametrize("deg", [0.5, 90, 180, 270, 359])
def test_wind_direction_round_trip(deg):
    u, v = -3 * np.sin(np.radians(deg)), -3 * np.cos(np.radians(deg))
    assert f.wind_direction(u, v) == pytest.approx(deg)
