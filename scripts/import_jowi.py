"""Load the real data into SQLite: Jowi bills (JSON) and Meteostat weather (CSV).

    python scripts/import_jowi.py            # replaces sales and calendar in the database
    python scripts/import_jowi.py --add      # adds only the new days, keeps everything else

For a new export: put the JSON file in data/, set LAST_DAY to its last COMPLETE
day, and run with --add. The real sales also become the labels of the forecasts
that were saved for those days.

The cleaning steps are the same as in the notebook, section 3:
UTC -> Tashkent time, order notes / packaging / refused dishes / empty bills /
partly recorded days removed, bulk lines limited to 10 portions. Only the main
dishes with at least 100 portions before the test period are kept. No names of
staff or guests are read. The prediction log and prep times are not touched.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from canteen import config, db  # noqa: E402
from canteen.features import default_calendar_row  # noqa: E402

FIRST_DAY, LAST_DAY = pd.Timestamp("2026-04-15"), pd.Timestamp("2026-12-16")   # fully recorded days
MAX_PER_LINE = 10
MIN_PORTIONS = 100
MAIN_WORDS = ["сендвич", "лаваш", "хот-дог", "кинг-дог", "дабл-дог", "паста", "хагги", "суп", "мастава",
              "с гарниром", "по домашнему", "по мексикански", "чиабат", "шаурма", "бургер", "пельмени",
              "пицца", "тако", "стейк", "завтрак", "wok", "блюдо"]


def read_bills(folder: Path) -> list[dict]:
    bills = {}
    for path in sorted(folder.glob("jowi_bills_*.json")):
        for b in json.loads(path.read_text(encoding="utf-8"))["bills"]:
            bills[b["id"]] = b                 # a bill in both exports is kept once
    if not bills:
        sys.exit(f"No jowi_bills_*.json files in {folder}")
    return list(bills.values())


def clean_sales(bills: list[dict]) -> pd.DataFrame:
    """One row per dish line, in the columns of the sales table (without food_id)."""
    rows = [{"date_time": b["openedAt"], "food_name": d["name"].strip(), "price": float(d["price"]),
             "quantity": float(d["quantity"])}
            for b in bills if float(b["financials"]["totalAmount"]) > 0
            for d in b["dishes"] if not d["isRefusal"]]
    df = pd.DataFrame(rows)
    df["date_time"] = pd.to_datetime(df["date_time"], utc=True, format="ISO8601") \
        .dt.tz_convert(str(config.TZ)).dt.tz_localize(None)
    df = df[df["date_time"].dt.normalize().between(FIRST_DAY, LAST_DAY)]
    df = df[df["price"] > 1]                                        # notes typed in as dishes
    df["quantity"] = df["quantity"].clip(upper=MAX_PER_LINE).astype(int)
    return df


def keep_main_dishes(df: pd.DataFrame) -> pd.DataFrame:
    """Frequent main dishes, with ids D01, D02, ... from the best seller down."""
    before_test = df[df["date_time"] < pd.Timestamp(config.TEST_START)].groupby("food_name")["quantity"].sum()
    frequent = before_test[before_test >= MIN_PORTIONS].sort_values(ascending=False)
    main = [d for d in frequent.index if any(w in d.lower() for w in MAIN_WORDS)]
    ids = {name: f"D{i:02d}" for i, name in enumerate(main, 1)}
    df = df[df["food_name"].isin(ids)].copy()
    df["food_id"] = df["food_name"].map(ids)
    df["date_time"] = df["date_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df.assign(discount=0.0, order_type="pos", sold_out=0, prepared=None, waste=None, store_closed=0)


def calendar_rows(folder: Path) -> list[dict]:
    w = pd.concat([pd.read_csv(p, encoding="utf-8-sig") for p in [*sorted(folder.glob("weather_*.csv")), *sorted(folder.glob("new_weather_*.csv"))]])
    w["date"] = pd.to_datetime(w["date"])
    return [{**default_calendar_row(r.date), "temperature": float(r.tavg), "rain": float(r.prcp), "wind": float(r.wspd)}
            for r in w.drop_duplicates("date").itertuples()]


def add_new_days(con, sales: pd.DataFrame, calendar: list[dict]):
    """Add only the days after the newest day in the database."""
    last = con.execute("SELECT MAX(substr(date_time, 1, 10)) FROM sales").fetchone()[0] or ""
    new = sales[sales["date_time"].str[:10] > last]
    if new.empty:
        print(f"Nothing to add: the database already has sales up to {last}.")
        return
    # weather: fill it in, but keep what the manager set for the day (holiday, exam week)
    for row in calendar:
        if row["date"] > last:
            saved = con.execute("SELECT * FROM calendar WHERE date=?", (row["date"],)).fetchone()
            weather = {c: row[c] for c in ("temperature", "rain", "wind")}
            db.upsert_calendar(con, {**(dict(saved) if saved else row), **weather})
    db.insert_sales(con, new, source="jowi")
    # real sales become the labels of saved forecasts; a dish that did not sell that day gets 0
    for day, rows in new.groupby(new["date_time"].str[:10]):
        sold = rows.groupby("food_id")["quantity"].sum()
        for (fid,) in con.execute("SELECT DISTINCT food_id FROM prediction_log WHERE target_date=?", (day,)).fetchall():
            con.execute("UPDATE prediction_log SET label=?, label_time=? WHERE target_date=? AND food_id=?",
                        (float(sold.get(fid, 0)), db.now_str(), day, fid))
        print(f"  {day}: {sold.sum()} portions added")
    con.commit()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", type=Path, default=config.ROOT / "data")
    ap.add_argument("--force", action="store_true", help="also delete sales typed in on the entry form")
    ap.add_argument("--add", action="store_true", help="add only the days that are not in the database yet")
    args = ap.parse_args()
    sales = keep_main_dishes(clean_sales(read_bills(args.folder)))
    con = db.connect()
    if args.add:
        add_new_days(con, sales, calendar_rows(args.folder))
        return
    typed = con.execute("SELECT COUNT(*) FROM sales WHERE source='form'").fetchone()[0]
    if typed and not args.force:
        sys.exit(f"The database has {typed} rows typed in on the entry form. Use --force to delete them.")
    con.execute("DELETE FROM sales")
    con.execute("DELETE FROM calendar")
    db.insert_sales(con, sales, source="jowi")
    for row in calendar_rows(args.folder):
        db.upsert_calendar(con, row)
    print(f"Loaded {len(sales):,} order lines, {sales['food_id'].nunique()} main dishes, "
          f"{sales['quantity'].sum():,} portions into {config.DB_PATH}")


if __name__ == "__main__":
    main()
