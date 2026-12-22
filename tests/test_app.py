"""The whole loop on a temporary database: forecast -> enter sales -> label."""
import numpy as np
import pandas as pd
import pytest

from canteen import config, db
from canteen.evaluation import range_width
from canteen.features import build_features
from canteen.forecast import forecast_day
from canteen.models import make_model


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("WEATHER_OFFLINE", "1")
    con = db.connect(tmp_path / "t.db")
    rng = np.random.default_rng(1)
    rows = [{"date_time": f"{d:%Y-%m-%d} 12:30:00", "food_id": f, "food_name": n, "quantity": int(rng.poisson(q)) + 1,
             "price": 30000.0, "order_type": "pos", "sold_out": 0, "store_closed": 0}
            for d in pd.date_range("2026-10-01", "2026-12-10") if d.dayofweek != 6
            for f, n, q in [("D01", "Club", 20), ("D02", "Soup", 3)]]
    db.insert_sales(con, pd.DataFrame(rows))
    X = build_features(db.daily_sales(con), db.calendar_df(con))
    model = make_model("linear_regression").fit(X, X[config.TARGET])
    meta = {"version": "t", "dishes": ["D01", "D02"], "feature_ranges": {"tavg": [0, 30]},
            "range_80": range_width(X[config.TARGET], np.clip(model.predict(X), 0, None))}
    return con, model, meta


def test_forecast_is_logged_and_labelled(setup):
    con, model, meta = setup
    items = forecast_day(con, model, meta, "2026-12-11")
    assert [i["food_name"] for i in items] == ["Club", "Soup"]            # best seller first
    assert all(i["lower"] <= i["forecast"] <= i["upper"] for i in items)
    assert sum(b["portions"] for b in items[0]["schedule"]) == items[0]["cook"]
    forecast_day(con, model, meta, "2026-12-11")                          # opening the page twice
    assert len(db.prediction_log(con)) == 2                               # does not log twice
    db.save_day_total(con, "2026-12-11", "D01", "Club", 25, False, None, None)
    log = db.prediction_log(con).set_index("food_id")
    assert log.at["D01", "label"] == 25 and pd.isna(log.at["D02", "label"])


def test_closed_on_sunday(setup):
    con, model, meta = setup
    assert forecast_day(con, model, meta, "2026-12-13") == []


def test_new_dish_uses_the_fallback_rule(setup):
    con, model, meta = setup
    db.save_day_total(con, "2026-12-09", "D99", "New dish", 7, False, None, None)
    by_id = {i["food_id"]: i for i in forecast_day(con, model, meta, "2026-12-11")}
    assert by_id["D99"]["method"].startswith("fallback") and by_id["D99"]["forecast"] == 7
    db.save_day_total(con, "2026-12-10", "D98", "Newest dish", 7, False, None, None)
    by_id = {i["food_id"]: i for i in forecast_day(con, model, meta, "2026-12-11")}
    assert by_id["D98"]["forecast"] is None                               # only known since yesterday


def test_todays_sales_are_shown_next_to_the_saved_forecast(setup):
    con, model, meta = setup
    before = {i["food_id"]: i for i in forecast_day(con, model, meta, "2026-12-11")}
    assert before["D01"]["sold"] is None                                  # not entered yet
    db.save_day_total(con, "2026-12-11", "D01", "Club", 25, False, None, None)
    con.execute("UPDATE prediction_log SET prediction=11 WHERE food_id='D01'")   # make the saved one different
    after = {i["food_id"]: i for i in forecast_day(con, model, meta, "2026-12-11")}
    assert after["D01"]["sold"] == 25 and after["D01"]["forecast"] == 11  # the saved forecast, not a new one
    assert len(db.prediction_log(con)) == 2                               # nothing logged after the sales are known


def test_dashboard_numbers_use_only_past_days(setup):
    from canteen import dashboard
    con, model, meta = setup
    dash = dashboard.build(con, "2026-12-11", 30)
    assert all(d < pd.Timestamp("2026-12-11") for d, _ in dash["recent"])   # no sales from the chosen day or later
    assert len(dash["recent"]) == 14 and dash["last_week"] is not None
    assert [name for name, _ in dash["weekdays"]] == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    assert dashboard.sales_chart(dash, "2026-12-11", 30).startswith("<svg")
