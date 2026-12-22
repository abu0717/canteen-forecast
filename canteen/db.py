"""SQLite storage.

Tables
------
sales           one row per order (from Excel) or one row per dish per day (from
                the entry form). Columns are exactly the "KFC Data" sheet.
calendar        one row per day. Columns are exactly the "Our Features" sheet.
prediction_log  every forecast the app serves; the real value is filled in later.
dish_settings   cooking time per dish, set by the manager (for the cooking schedule).
"""
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS sales (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    date_time    TEXT NOT NULL,      -- 'YYYY-MM-DD HH:MM:SS', Tashkent time
    food_id      TEXT NOT NULL,
    food_name    TEXT,
    quantity     INTEGER NOT NULL,   -- portions sold in this row
    price        REAL,               -- price of one portion in som (empty on the entry form)
    discount     REAL DEFAULT 0,     -- share of the price, 0.0 - 1.0
    order_type   TEXT,               -- dine_in / takeaway / delivery / daily_total
    sold_out     INTEGER DEFAULT 0,  -- 1 if the dish ran out that day
    prepared     INTEGER,            -- portions cooked that day
    waste        INTEGER,            -- portions thrown away that day
    store_closed INTEGER DEFAULT 0,
    source       TEXT DEFAULT 'excel'
);
CREATE TABLE IF NOT EXISTS calendar (
    date          TEXT PRIMARY KEY,  -- 'YYYY-MM-DD'
    weekday       TEXT,
    is_holiday    INTEGER DEFAULT 0,
    is_exam_week  INTEGER DEFAULT 0,
    is_class_day  INTEGER DEFAULT 1,
    temperature   REAL,              -- daily mean, deg C
    rain          REAL,              -- daily precipitation, mm
    wind          REAL               -- daily mean wind speed, km/h
);
CREATE TABLE IF NOT EXISTS dish_settings (
    food_id       TEXT PRIMARY KEY,
    prep_minutes  INTEGER NOT NULL   -- how long one batch takes to cook
);
CREATE TABLE IF NOT EXISTS prediction_log (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    time          TEXT NOT NULL,     -- when the prediction was made (Tashkent time)
    target_date   TEXT NOT NULL,     -- the day being forecast
    food_id       TEXT NOT NULL,
    input         TEXT NOT NULL,     -- the feature row as JSON (no personal data)
    prediction    REAL NOT NULL,
    lower         REAL,
    upper         REAL,
    confidence    REAL,              -- half-width of the 80% range, in portions
    method        TEXT,              -- 'model' or the fallback rule used
    model_version TEXT NOT NULL,
    label         REAL,              -- real portions sold, filled in later
    label_time    TEXT
);
"""

SALES_COLUMNS = ["date_time", "food_id", "food_name", "quantity", "price", "discount", "order_type",
                 "sold_out", "prepared", "waste", "store_closed"]


def now_local() -> datetime:
    return datetime.now(config.TZ)


def now_str() -> str:
    return now_local().strftime("%Y-%m-%d %H:%M:%S")


def connect(path=None) -> sqlite3.Connection:
    path = Path(path) if path else config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    # databases made before the price and wind columns existed
    for table, column in [("sales", "price"), ("calendar", "wind")]:
        if column not in [r["name"] for r in con.execute(f"PRAGMA table_info({table})")]:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {column} REAL")
    return con


# ------------------------------------------------------------------ reading

def daily_sales(con) -> pd.DataFrame:
    """One row per (date, dish): the table the model learns from.

    quantity is SUMMED over the orders of the day. sold_out / prepared / waste /
    store_closed describe the whole day, so the sheet may repeat them on every
    order row: we take MAX, which gives the same value once.
    """
    df = pd.read_sql_query(
        """
        SELECT substr(date_time, 1, 10)      AS date,
               food_id,
               MAX(food_name)                AS food_name,
               SUM(quantity)                 AS quantity,
               AVG(COALESCE(discount, 0))    AS discount,
               MAX(COALESCE(sold_out, 0))    AS sold_out,
               MAX(prepared)                 AS prepared,
               MAX(waste)                    AS waste,
               MAX(COALESCE(store_closed,0)) AS store_closed
        FROM sales GROUP BY 1, 2 ORDER BY 1, 2
        """, con)
    prices = pd.read_sql_query("SELECT substr(date_time, 1, 10) AS date, food_id, price FROM sales", con)
    prices["price"] = prices["price"].astype(float)
    median = prices.groupby(["date", "food_id"], as_index=False)["price"].median()
    df = df.merge(median, on=["date", "food_id"], how="left")
    df["date"] = pd.to_datetime(df["date"])
    return df


def calendar_df(con) -> pd.DataFrame:
    df = pd.read_sql_query("SELECT * FROM calendar ORDER BY date", con)
    df["date"] = pd.to_datetime(df["date"])
    return df


def dishes(con) -> pd.DataFrame:
    """Every dish ever sold, with the last day it was sold (entries of 0 do not count)."""
    return pd.read_sql_query(
        """SELECT food_id, MAX(food_name) AS food_name, MAX(substr(date_time,1,10)) AS last_seen
           FROM sales WHERE quantity > 0 GROUP BY food_id ORDER BY food_id""", con)


def prediction_log(con) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM prediction_log ORDER BY id", con)


# ------------------------------------------------------------------ writing

def insert_sales(con, rows: pd.DataFrame, source="excel"):
    rows = rows.reindex(columns=SALES_COLUMNS)
    rows["source"] = source
    rows.to_sql("sales", con, if_exists="append", index=False)
    con.commit()


def save_day_total(con, date: str, food_id: str, food_name: str, quantity: int,
                   sold_out: bool, prepared, waste):
    """Entry form: one row holds the whole day of one dish. Entering the same
    day again replaces the old value instead of adding to it."""
    con.execute("DELETE FROM sales WHERE substr(date_time,1,10)=? AND food_id=?", (date, food_id))
    con.execute(
        """INSERT INTO sales (date_time, food_id, food_name, quantity, discount, order_type,
                              sold_out, prepared, waste, store_closed, source)
           VALUES (?,?,?,?,0,'daily_total',?,?,?,0,'form')""",
        (f"{date} 23:59:00", food_id, food_name, int(quantity), int(sold_out), prepared, waste))
    # the real sales become the label of every forecast made for that day
    con.execute("UPDATE prediction_log SET label=?, label_time=? WHERE target_date=? AND food_id=?",
                (float(quantity), now_str(), date, food_id))
    con.commit()


def has_sales(con, date: str, food_id: str) -> bool:
    return con.execute("SELECT 1 FROM sales WHERE substr(date_time,1,10)=? AND food_id=?",
                       (date, food_id)).fetchone() is not None


def upsert_calendar(con, row: dict):
    row = {"wind": None, **row}
    con.execute(
        """INSERT INTO calendar (date, weekday, is_holiday, is_exam_week, is_class_day, temperature, rain, wind)
           VALUES (:date,:weekday,:is_holiday,:is_exam_week,:is_class_day,:temperature,:rain,:wind)
           ON CONFLICT(date) DO UPDATE SET weekday=excluded.weekday, is_holiday=excluded.is_holiday,
             is_exam_week=excluded.is_exam_week, is_class_day=excluded.is_class_day,
             temperature=excluded.temperature, rain=excluded.rain,
             wind=excluded.wind""", row)
    con.commit()


def log_prediction(con, target_date, food_id, features: dict, prediction, lower, upper,
                   method, model_version):
    """Write one forecast to the prediction log, unless the same forecast
    (same day, dish, model and inputs) is already there - so reopening the
    page does not create duplicates."""
    inp = json.dumps(features, default=str, sort_keys=True)
    exists = con.execute(
        "SELECT 1 FROM prediction_log WHERE target_date=? AND food_id=? AND model_version=? AND input=?",
        (target_date, food_id, model_version, inp)).fetchone()
    if exists:
        return
    con.execute(
        """INSERT INTO prediction_log (time, target_date, food_id, input, prediction, lower, upper,
                                       confidence, method, model_version)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (now_str(), target_date, food_id, inp, float(prediction), lower, upper,
         round((upper - lower) / 2, 1), method, model_version))
    con.commit()



def prep_minutes(con) -> dict:
    """{food_id: minutes} for dishes the manager has set."""
    return {r["food_id"]: r["prep_minutes"] for r in con.execute("SELECT * FROM dish_settings")}


def set_prep_minutes(con, food_id: str, minutes: int):
    con.execute("""INSERT INTO dish_settings (food_id, prep_minutes) VALUES (?, ?)
                   ON CONFLICT(food_id) DO UPDATE SET prep_minutes=excluded.prep_minutes""",
                (food_id, int(minutes)))
    con.commit()
