"""Cooking schedule: batches add up, times are right, the pattern is learned from order times."""
import pandas as pd

from canteen import config, db
from canteen.schedule import learn_profiles, make_schedule, shares_for, slot_of, split_portions


def test_split_always_adds_up_to_the_total():
    for total in [0, 1, 7, 79, 250]:
        assert sum(split_portions(total, [0.1, 0.45, 0.15, 0.30])) == total


def test_start_cooking_is_slot_start_minus_prep_time():
    batches = make_schedule(10, [0, 1, 0, 0], prep_minutes=45)
    assert batches == [{"slot": "Lunch", "ready_by": "12:00", "until": "14:00", "portions": 10,
                        "start_cooking": "11:15"}]


def test_orders_outside_opening_hours_go_to_first_or_last_slot():
    assert slot_of(pd.Series(["07:30", "09:00", "12:00", "14:00", "22:10"])).tolist() == [0, 0, 1, 2, 3]


def test_profile_is_learned_from_order_times(tmp_path):
    con = db.connect(tmp_path / "t.db")
    rows = [{"date_time": f"2026-05-04 {t}", "food_id": "D01", "food_name": "Burger", "quantity": 1,
             "discount": 0, "order_type": "dine_in", "sold_out": 0, "prepared": None, "waste": None,
             "store_closed": 0} for t in ["12:00:00"] * 300 + ["18:00:00"] * 100]
    db.insert_sales(con, pd.DataFrame(rows))
    shares = shares_for(learn_profiles(con), "D01", class_day=1)
    assert abs(sum(shares) - 1) < 1e-9
    assert shares[1] > 0.6 and shares[3] > 0.2          # mostly lunch, some evening
    # a dish with no orders falls back to the all-dish pattern
    assert shares_for(learn_profiles(con), "D99", class_day=1) == learn_profiles(con)[("_all", 1)]


def test_daily_totals_from_the_form_are_ignored(tmp_path):
    con = db.connect(tmp_path / "t.db")
    db.save_day_total(con, "2026-05-04", "D01", "Burger", 50, False, None, None)
    assert learn_profiles(con) == {}                      # no order times -> no pattern
    assert shares_for({}, "D01", 1) == [1 / len(config.SLOTS)] * len(config.SLOTS)
