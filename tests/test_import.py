"""Adding a new Jowi export must not touch old days, and must label saved forecasts."""
import pandas as pd

from canteen import db
from scripts.import_jowi import add_new_days


def sale(day, fid, qty):
    return {"date_time": f"{day} 12:30:00", "food_id": fid, "food_name": fid, "quantity": qty, "price": 30000.0}


def test_add_only_new_days_and_label_forecasts(tmp_path):
    con = db.connect(tmp_path / "t.db")
    db.insert_sales(con, pd.DataFrame([sale("2026-12-10", "D01", 20)]), source="jowi")
    for fid in ("D01", "D02"):
        db.log_prediction(con, "2026-12-11", fid, {}, 5, 2, 9, "model", "v1")
    export = pd.DataFrame([sale("2026-12-10", "D01", 99), sale("2026-12-11", "D01", 7), sale("2026-12-11", "D01", 1)])
    weather = [{"date": "2026-12-11", "weekday": "Fri", "is_holiday": 0, "is_exam_week": 0, "is_class_day": 1,
                "temperature": 3.8, "rain": 3.6, "wind": 3.8}]
    add_new_days(con, export, weather)
    add_new_days(con, export, weather)                                    # running it twice changes nothing
    per_day = dict(con.execute("SELECT substr(date_time,1,10), SUM(quantity) FROM sales GROUP BY 1").fetchall())
    assert per_day == {"2026-12-10": 20, "2026-12-11": 8}
    labels = dict(con.execute("SELECT food_id, label FROM prediction_log").fetchall())
    assert labels == {"D01": 8, "D02": 0}                                 # D02 did not sell: a real 0
