"""Data checks: cleaning rules and no leakage in the features."""
import pandas as pd

from canteen import config
from canteen.features import build_features, to_flag
from scripts.import_excel import clean_sales
from scripts.import_jowi import clean_sales as clean_jowi


def raw_rows(**changes):
    row = {"date_time": "2026-05-04 12:00:00", "food_id": "D01", "food_name": "Burger", "quantity": 3,
           "discount": 0, "order_type": "dine_in", "sold_out": "no", "prepared": 50, "waste": 2,
           "store_closed": 0}
    row.update(changes)
    return pd.DataFrame([row])


def test_good_row_is_kept():
    good, bad = clean_sales(raw_rows())
    assert len(good) == 1 and len(bad) == 0


def test_bad_rows_are_rejected_with_a_reason():
    df = pd.concat([raw_rows(quantity=-1), raw_rows(quantity="abc"), raw_rows(date_time="not a date"),
                    raw_rows(quantity=99999)])
    good, bad = clean_sales(df)
    assert len(good) == 0 and len(bad) == 4
    assert set(bad["reason"]) == {"negative quantity", "quantity is not a number", "bad date_time",
                                  "quantity above 2000"}


def test_discount_in_percent_becomes_share():
    good, _ = clean_sales(raw_rows(discount=20))
    assert good["discount"].iloc[0] == 0.2


def test_yes_no_flags():
    assert to_flag(pd.Series(["yes", "TRUE", 1, "1.0", "ha", "no", "", None, 0])).tolist() == \
        [1, 1, 1, 1, 1, 0, 0, 0, 0]


def make_daily(n_days=60):
    """Two dishes, Monday to Saturday."""
    days = [d for d in pd.date_range("2026-03-02", periods=n_days) if d.dayofweek != 6]
    return pd.concat([pd.DataFrame({"date": days, "food_id": f, "food_name": n, "quantity": range(q, q + len(days)),
                                    "price": 20000.0, "discount": 0.0, "sold_out": 0, "store_closed": 0})
                      for f, n, q in [("D01", "Burger", 10), ("D02", "Soup", 3)]], ignore_index=True)


NO_CALENDAR = pd.DataFrame()
PAST = config.PAST_SALES + ["price"]


def pick(f, day, dish="D01"):
    return f[(f["date"] == day) & (f["food_id"] == dish)].iloc[0]


def test_lag_7_is_same_weekday_last_week():
    f = build_features(make_daily(), NO_CALENDAR)
    assert pick(f, "2026-03-20")["lag_7"] == pick(f, "2026-03-13")["quantity"]


def test_no_leakage_from_yesterday_or_today():
    """Changing the sales of D and D-1 must not change the features of day D:
    at forecast time (afternoon of D-1) those numbers are not known yet."""
    daily = make_daily()
    target = pd.Timestamp("2026-04-09")
    before = build_features(daily, NO_CALENDAR)
    changed = daily.copy()
    changed.loc[changed["date"].isin([target, target - pd.Timedelta(days=1)]), ["quantity", "price"]] = 9999
    after = build_features(changed, NO_CALENDAR)
    pd.testing.assert_frame_equal(before.loc[before["date"] == target, PAST], after.loc[after["date"] == target, PAST])


def test_serving_features_equal_training_features():
    """The app builds one day, train.py builds all days: the numbers must be the same."""
    daily, day = make_daily(), pd.Timestamp("2026-04-09")
    training = build_features(daily, NO_CALENDAR)
    training = training[training["date"] == day].reset_index(drop=True)
    serving = build_features(daily[daily["date"] < day - pd.Timedelta(days=1)], NO_CALENDAR, day)
    # total_7_days and the rest only need days up to D-2
    pd.testing.assert_frame_equal(training[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES],
                                  serving[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES])


def test_open_day_without_a_sale_is_zero_but_closed_day_is_unknown():
    daily = make_daily()
    gone = (daily["date"] == "2026-03-13") & (daily["food_id"] == "D02")          # only the soup did not sell
    f = build_features(daily[~gone], NO_CALENDAR)
    assert pick(f, "2026-03-13", "D02")["quantity"] == 0 and pick(f, "2026-03-20", "D02")["lag_7"] == 0
    f = build_features(daily[daily["date"] != "2026-03-13"], NO_CALENDAR)         # nothing sold: closed
    assert "2026-03-13" not in set(f["date"].dt.strftime("%Y-%m-%d"))
    assert pick(f, "2026-03-20", "D02")["lag_7"] > 0                              # filled from other days


def test_academic_calendar_in_features():
    f = build_features(make_daily(), NO_CALENDAR)
    assert pick(f, "2026-03-17")["exam"] == 1 and pick(f, "2026-03-13")["pre_exam"] == 1
    assert pick(f, "2026-03-10")["days_into_semester"] == 37


def test_jowi_cleaning():
    dish = {"name": "Суп", "price": "25000", "quantity": "1.000", "isRefusal": False}
    bill = {"id": "1", "openedAt": "2026-05-04T07:30:00.000+00:00", "financials": {"totalAmount": "25000"},
            "dishes": [dish, {**dish, "quantity": "24"}, {**dish, "price": "1"}, {**dish, "isRefusal": True}]}
    empty = {**bill, "id": "2", "financials": {"totalAmount": "0"}}
    first_evening = {**bill, "id": "3", "openedAt": "2026-04-14T14:00:00.000+00:00"}
    out = clean_jowi([bill, empty, first_evening])
    assert out["quantity"].tolist() == [1, 10]                     # bulk line limited, note and refusal removed
    assert str(out["date_time"].iloc[0]) == "2026-05-04 12:30:00"  # UTC -> Tashkent
