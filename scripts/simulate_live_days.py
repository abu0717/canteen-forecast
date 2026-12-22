"""Rehearse the live loop on a COPY of the database, with SYNTHETIC days.

For each simulated day: the app's forecast is made and logged, then a fake
"actual sales" number is entered like the manager would, which fills the label.
Afterwards you can try monitoring, the weekly summary and promote.py without
touching the real database or models.

    python scripts/simulate_live_days.py --days 14
    export DB_PATH=data/sim/canteen.db MODELS_DIR=data/sim/models REPORTS_DIR=data/sim/reports WEATHER_OFFLINE=1
    python train.py --version v2 --holdout-days 7
    python promote.py --candidate v2
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SIM = ROOT / "data" / "sim"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=14)
    args = ap.parse_args()

    # 1. copy the real database and models into data/sim and point the code at the copy
    if SIM.exists():
        shutil.rmtree(SIM)
    SIM.mkdir(parents=True)
    shutil.copy(ROOT / "data" / "canteen.db", SIM / "canteen.db")
    shutil.copytree(ROOT / "models", SIM / "models")
    shutil.copytree(ROOT / "reports", SIM / "reports")
    os.environ["DB_PATH"] = str(SIM / "canteen.db")
    os.environ["MODELS_DIR"] = str(SIM / "models")
    os.environ["REPORTS_DIR"] = str(SIM / "reports")
    os.environ["WEATHER_OFFLINE"] = "1"
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import pandas as pd

    from canteen import db, registry
    from canteen.features import default_calendar_row
    from canteen.forecast import forecast_day

    rng = np.random.default_rng(7)
    con = db.connect()
    model, meta = registry.load_live()
    day = db.daily_sales(con)["date"].max()
    for _ in range(args.days):
        day += pd.Timedelta(days=1)
        # synthetic weather for the day, then the forecast exactly as the app makes it
        db.upsert_calendar(con, {**default_calendar_row(day), "temperature": float(rng.normal(3, 3)),
                                 "rain": 0.0, "wind": 5.0})
        for f in forecast_day(con, model, meta, day):
            if f["forecast"] is None:
                continue
            # fake "true" sales: December demand runs ~15% above what v1 expects
            actual = int(rng.poisson(f["forecast"] * 1.15))
            db.save_day_total(con, f"{day:%Y-%m-%d}", f["food_id"], f["food_name"], actual,
                              sold_out=False, prepared=None, waste=None)
    print(f"Simulated {args.days} SYNTHETIC live days up to {day:%Y-%m-%d} in {SIM}")
    print("Use them with:\n  export DB_PATH=data/sim/canteen.db MODELS_DIR=data/sim/models REPORTS_DIR=data/sim/reports WEATHER_OFFLINE=1")


if __name__ == "__main__":
    main()
