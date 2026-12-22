"""Model smoke tests: baselines behave as described, every candidate fits and
predicts, and the released model (if any) loads and gives sane numbers."""
import numpy as np
import pandas as pd
import pytest

from canteen import config, registry
from canteen.evaluation import add_range
from canteen.forecast import exam_effect
from canteen.models import CANDIDATES, make_model


def toy_features(n_days=60, dishes=("Burger", "Soup")):
    rng = np.random.default_rng(0)
    rows = []
    for d in pd.date_range("2026-02-02", periods=n_days):
        for k, dish in enumerate(dishes):
            rows.append({**dict.fromkeys(config.NUMERIC_FEATURES, 0.0), "date": d, "dish": dish,
                         "weekday": d.strftime("%a"), "quantity": 30 + 20 * k + rng.integers(-5, 5),
                         "lag_7": 30.0 + 20 * k, "tavg": rng.normal(10, 3)})
    return pd.DataFrame(rows)


def test_dummy_is_median_per_dish():
    X = toy_features()
    m = make_model("dummy_median").fit(X, X["quantity"])
    expected = X.groupby("dish")["quantity"].median()
    assert m.predict(X.head(2)).tolist() == [expected["Burger"], expected["Soup"]]


def test_smart_baseline_uses_last_week():
    X = toy_features()
    assert make_model("same_weekday_last_week").fit(X, X["quantity"]).predict(X.head(2)).tolist() == [30, 50]


@pytest.mark.parametrize("name,params", CANDIDATES)
def test_every_candidate_fits_and_predicts(name, params):
    X = toy_features()
    p = make_model(name, **params).fit(X, X["quantity"]).predict(X)
    assert len(p) == len(X) and np.isfinite(p).all()


def test_unknown_dish_and_missing_weather_do_not_crash():
    X = toy_features()
    m = make_model(config.FINAL_MODEL).fit(X, X["quantity"])
    new = X.head(1).assign(dish="Pizza", tavg=np.nan, prcp=np.nan, wspd=np.nan)
    assert np.isfinite(m.predict(new)).all()


def test_range_is_wider_for_busy_dishes():
    z = [-1.0, 1.5]
    assert add_range(0.2, z)[0] == 0                                     # never negative
    small, big = add_range(2, z), add_range(25, z)
    assert small[0] <= 2 <= small[1] and big[1] - big[0] > small[1] - small[0]


def test_exam_effect_compares_with_a_day_without_exams():
    X = toy_features()
    X.loc[X.index % 3 == 0, "exam"] = 1.0
    X["quantity"] += 10 * X["exam"]                                      # exams add 10 portions
    m = make_model("linear_regression").fit(X, X["quantity"])
    day = X[X["exam"] == 1].head(2)
    assert all(abs(d - 10) < 3 for d in exam_effect(m, day, m.predict(day)))
    normal = X[X["exam"] == 0].head(2)
    assert exam_effect(m, normal, m.predict(normal)) is None


@pytest.mark.skipif(not (config.MODELS_DIR / "registry.json").exists(), reason="no released model")
def test_released_model_loads_and_predicts_sane_values():
    model, meta = registry.load_live()
    assert {"version", "cv_mae", "dishes", "range_80"} <= meta.keys()
    p = model.predict(toy_features())
    assert np.isfinite(p).all() and (p > -5).all() and (p < config.MAX_PORTIONS).all()
