import numpy as np
import pandas as pd
import pytest

from agentweather import features
from agentweather.training import metrics, models
from agentweather.training.data import OUTPUTS, split, truth
from agentweather.training.sarimax import SarimaxModel

torch = pytest.importorskip("torch")
from agentweather.training.lstm import LstmModel  # noqa: E402


def test_split_is_in_time_order_without_overlapping_targets(table):
    train, val, test = split(table)
    day = pd.Timedelta(hours=24)
    assert train.index[-1] + day < val.index[0]
    assert val.index[-1] + day < test.index[0]
    assert len(test) == 14 * 24
    assert truth(test)["temperature_c"].notna().all()


def test_naive_is_the_value_24_hours_earlier(table):
    predicted = models.Naive().predict(table)
    row = table.index[10]
    assert predicted.loc[row, "aqi"] == table.loc[row, "aqi"]
    assert truth(table).loc[row, "aqi"] == table.loc[row + pd.Timedelta(hours=24), "aqi"]
    speed = table.loc[row + pd.Timedelta(hours=24), "wind_speed_ms"]
    assert truth(table).loc[row, "wind_speed_ms"] == pytest.approx(speed)


def test_angle_error_wraps_around_north():
    assert metrics.angle_error(pd.Series([359.0, 10.0]), pd.Series([1.0, 190.0])).tolist() == [2, 180]


def test_perfect_forecast_scores_perfectly(table):
    real = truth(split(table)[2])
    result = metrics.score(real, real)
    assert result["rmse"].max() == pytest.approx(0, abs=1e-6)
    assert result.loc["aqi", "r2"] == 1


@pytest.mark.parametrize("model", [models.RidgeModel(), models.ForestModel(trees=5)])
def test_models_fit_and_stay_in_range(table, model):
    train, val, _ = split(table)
    predicted = model.fit(train).predict(val)
    assert list(predicted.columns) == OUTPUTS
    assert not any(c.startswith(("target_", "imputed_")) for c in model.columns)
    assert predicted.notna().all().all()
    assert predicted["rain_probability"].between(0, 1).all()
    assert predicted["aqi"].between(0, 500).all()
    metrics.score(truth(val), predicted)


def test_sarimax_uses_only_what_is_known_at_forecast_time(table):
    train, val, _ = split(table)
    model = SarimaxModel(outputs=["aqi", "rain_probability"], jobs=1).fit(train)
    predicted = model.predict(val, past=table)
    assert predicted.notna().all().all()
    assert predicted["rain_probability"].between(0, 1).all()

    cut = val.index[30]
    changed = table.copy()
    changed.loc[changed.index > cut, ["aqi", "precipitation_mm", "pressure_hpa"]] = 400.0
    again = model.predict(changed.loc[val.index], past=changed)
    pd.testing.assert_frame_equal(predicted.loc[:cut], again.loc[:cut])
    assert not np.allclose(predicted["aqi"].iloc[31:], again["aqi"].iloc[31:])


def test_lstm_fits_and_refuses_rows_without_history(table):
    train, val, _ = split(table)
    model = LstmModel(epochs=2).fit(train)
    predicted = model.predict(val, past=table)
    assert list(predicted.columns) == OUTPUTS
    assert predicted.notna().all().all()
    assert predicted["rain_probability"].between(0, 1).all()
    with pytest.raises(ValueError):
        model.predict(val)  # the first rows of val have no 48 hours before them in val alone


def test_lstm_uses_only_what_is_known_at_forecast_time(table):
    train, val, _ = split(table)
    model = LstmModel(epochs=1).fit(train)
    cut = val.index[30]
    changed = table.copy()
    changed.loc[changed.index > cut, features.BASE] = 400.0
    before = model.predict(val.loc[:cut], past=table)
    after = model.predict(changed.loc[val.index].loc[:cut], past=changed)
    pd.testing.assert_frame_equal(before, after)


def test_forecaster_takes_each_metric_from_its_chosen_model(table):
    from agentweather.training.forecaster import Forecaster

    class Constant:
        def __init__(self, value):
            self.value = value

        def predict(self, df, past=None):
            return pd.DataFrame(self.value, index=df.index, columns=OUTPUTS)

    choice = {m: "a" for m in ["aqi", "temperature_c", "precipitation_mm", "rain_probability",
                               "humidity_pct", "uv_index", "wind_speed_ms"]}
    choice["wind_direction_deg"] = "b"
    forecast = Forecaster(choice, {"a": Constant(1.0), "b": Constant(2.0), "unused": None}).predict(table)
    assert (forecast["aqi"] == 1.0).all()
    assert (forecast[["wind_u", "wind_v"]] == 2.0).all().all()
    with pytest.raises(ValueError):
        Forecaster({"aqi": "a"}, {"a": Constant(1.0)})


def test_best_model_per_metric_ignores_the_baseline():
    from agentweather.training.forecaster import best_per_metric

    table = pd.DataFrame({"model": ["naive", "ridge", "lstm", "naive", "ridge"],
                          "metric": ["aqi", "aqi", "aqi", "uv_index", "uv_index"],
                          "rmse": [1.0, 3.0, 2.0, 0.1, 0.2]})
    assert best_per_metric(table) == {"aqi": "lstm", "uv_index": "ridge"}


def test_new_forecaster_must_beat_the_champion(table):
    from agentweather.training.forecaster import mean_gain, should_replace

    assert should_replace(5.0, None)
    assert should_replace(5.5, 5.0)
    assert not should_replace(5.0, 5.0)
    assert not should_replace(15.1841, 15.1836)  # noise between two runs
    assert not should_replace(4.0, 6.0)
    _, val, _ = split(table)
    assert mean_gain(models.Naive(), val, table) == pytest.approx(0.0)


def test_a_metric_keeps_its_model_unless_another_is_clearly_better():
    from agentweather.training.forecaster import best_per_metric

    scores = pd.DataFrame([("aqi", "naive", 1.0), ("aqi", "ridge", 30.0), ("aqi", "lstm", 33.0),
                           ("humidity_pct", "ridge", 6.69), ("humidity_pct", "lstm", 6.70)],
                          columns=["metric", "model", "rmse"])
    assert best_per_metric(scores) == {"aqi": "ridge", "humidity_pct": "ridge"}
    in_use = {"aqi": "lstm", "humidity_pct": "lstm"}
    assert best_per_metric(scores, in_use) == {"aqi": "ridge", "humidity_pct": "lstm"}


def test_shap_values_add_up_to_the_forecast(table):
    from agentweather.explain import _per_target

    train, val, _ = split(table)
    rows = val.iloc[:20]
    for model in (models.RidgeModel().fit(train), models.ForestModel(trees=10).fit(train)):
        fitted = model.models["temperature_c"]
        effect = _per_target(model, "temperature_c", rows).sum(axis=1)
        rest = fitted.predict(rows[model.columns]) - effect
        assert rest.std() == pytest.approx(0, abs=1e-6)  # the same starting point for every row


def test_every_metric_can_be_explained(table):
    from agentweather.explain import importance
    from agentweather.training.forecaster import Forecaster

    train, val, _ = split(table)
    choice = {"aqi": "lstm", "temperature_c": "ridge", "precipitation_mm": "ridge",
              "rain_probability": "random_forest", "humidity_pct": "random_forest", "uv_index": "ridge",
              "wind_speed_ms": "sarimax", "wind_direction_deg": "ridge"}
    fitted = {"lstm": LstmModel(epochs=1).fit(train), "ridge": models.RidgeModel().fit(train),
              "random_forest": models.ForestModel(trees=5).fit(train),
              "sarimax": SarimaxModel(["wind_speed_ms"], jobs=1).fit(train)}
    result = importance(Forecaster(choice, fitted), val.iloc[:10], table)
    assert set(result["metric"]) == set(choice)
    assert result["importance"].notna().all()
    assert result.groupby("metric")["share"].sum().to_numpy() == pytest.approx(1.0)
