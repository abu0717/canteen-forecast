"""Serving: forecast every active dish for one day, log it, flag unusual inputs."""

import os

import numpy as np
import pandas as pd

from . import config, db
from .evaluation import add_range
from .features import build_features, default_calendar_row
from .schedule import learn_profiles, make_schedule, shares_for


def fetch_weather(day: pd.Timestamp) -> dict | None:
    """The weather FORECAST for `day` from Open-Meteo (free, no key, sends no
    personal data). Returns None when offline; the model then fills the gap
    with the training median (SimpleImputer)."""
    if os.environ.get("WEATHER_OFFLINE") == "1":
        return None
    try:
        import requests

        d = day.strftime("%Y-%m-%d")
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            timeout=4,
            params={
                "latitude": config.LAT,
                "longitude": config.LON,
                "timezone": "Asia/Tashkent",
                "daily": "temperature_2m_mean,precipitation_sum,wind_speed_10m_mean",
                "start_date": d,
                "end_date": d,
            },
        )
        r.raise_for_status()
        daily = r.json()["daily"]
        return {
            "temperature": daily["temperature_2m_mean"][0],
            "rain": daily["precipitation_sum"][0],
            "wind": daily["wind_speed_10m_mean"][0],
        }
    except Exception:
        return None


def ensure_calendar(con, day: pd.Timestamp) -> dict:
    """Make sure the calendar has a row for `day`; fill missing weather from the forecast."""
    key = day.strftime("%Y-%m-%d")
    row = con.execute("SELECT * FROM calendar WHERE date=?", (key,)).fetchone()
    row = dict(row) if row else default_calendar_row(day)
    if row.get("temperature") is None:
        weather = fetch_weather(day)
        if weather:
            row.update(weather)
    db.upsert_calendar(con, row)
    return row


def active_dishes(con, day: pd.Timestamp) -> pd.DataFrame:
    """Dishes sold at least once in the 30 days before `day`."""
    d = db.dishes(con)
    return d[pd.to_datetime(d["last_seen"]) >= day - pd.Timedelta(days=30)].reset_index(
        drop=True
    )


def last_sales_day(con):
    """Newest day with sales in the database, or None."""
    last = db.dishes(con)["last_seen"].max()
    return pd.Timestamp(last).date() if isinstance(last, str) else None


def exam_effect(model, feats: pd.DataFrame, preds) -> np.ndarray | None:
    """How much an exam day changes the forecast, per dish: predict the same day
    again with the exam flag switched off and take the difference. None on normal days."""
    if feats["exam"].iloc[0] != 1:
        return None
    return preds - np.clip(model.predict(feats.assign(exam=0.0)), 0, None)


def day_results(con, day: pd.Timestamp) -> tuple[dict, dict]:
    """Real sales entered for this day, and the last forecast saved for it, per dish."""
    date = day.strftime("%Y-%m-%d")
    sold = dict(
        con.execute(
            "SELECT food_id, SUM(quantity) FROM sales WHERE substr(date_time, 1, 10)=? "
            "GROUP BY food_id",
            (date,),
        ).fetchall()
    )
    saved = {
        r[0]: r[1:]
        for r in con.execute(
            "SELECT food_id, prediction, lower, upper FROM prediction_log "
            "WHERE target_date=? ORDER BY id",
            (date,),
        ).fetchall()
    }
    return sold, saved


def forecast_day(con, model, meta: dict, day, log: bool = True) -> list[dict]:
    """One forecast per active dish, best sellers first. Empty on Sundays (closed).
    A dish the model never saw in training gets the smart baseline (same weekday
    last week), and the page says so.
    Once real sales of the day are entered, they are shown next to the forecast that
    was saved BEFORE. Nothing new is logged then, so the comparison stays honest."""
    day = pd.Timestamp(day).normalize()
    cal = ensure_calendar(con, day)
    dishes = active_dishes(con, day)
    if dishes.empty or day.dayofweek == 6:
        return []
    feats = build_features(db.daily_sales(con), db.calendar_df(con), day)
    rows = {}
    if len(feats):
        feats["pred"] = np.clip(model.predict(feats), 0, None)
        effects = exam_effect(model, feats, feats["pred"].to_numpy())
        feats["exam_effect"] = effects if effects is not None else np.nan
        rows = {r["food_id"]: r for _, r in feats.iterrows()}

    known = set(meta["dishes"])
    temp_lo, temp_hi = meta["feature_ranges"]["tavg"]
    profiles, prep = (
        learn_profiles(con),
        db.prep_minutes(con),
    )  # for the cooking schedule
    sold, saved = day_results(con, day)
    results = []
    for fid, name in zip(dishes["food_id"], dishes["food_name"]):
        item = {
            "food_id": fid,
            "food_name": name,
            "method": "model",
            "warnings": [],
            "forecast": None,
            "lower": None,
            "upper": None,
            "cook": None,
            "schedule": [],
            "sold": sold.get(fid, 0 if sold else None),  # None = day not entered yet
            "prep_minutes": prep.get(fid, config.DEFAULT_PREP_MINUTES),
        }
        results.append(item)
        row = rows.get(fid)
        if row is None:  # first sold yesterday, or not sold for 4 weeks
            item["method"] = "no history yet: cook as usual and enter today's sales"
            continue
        pred = float(row["pred"])
        if fid not in known:
            item["warnings"].append("new dish: not in training data")
            item["method"] = "fallback: same weekday last week"
            pred = float(row["lag_7"])
        # inputs unlike the training data, shown on the page and the monitoring page
        if pd.notna(row["tavg"]) and not (temp_lo - 3 <= row["tavg"] <= temp_hi + 3):
            item["warnings"].append(
                f"temperature {row['tavg']:.0f}°C outside training range"
            )
        if cal["is_holiday"] == 1:
            item["warnings"].append(
                "holiday: the model does not know holidays, sales may be lower"
            )

        lower, upper = add_range(pred, meta["range_80"])
        if sold and fid in saved:
            pred, lower, upper = saved[fid][0], int(saved[fid][1]), int(saved[fid][2])
        item.update(forecast=round(pred), lower=lower, upper=upper)
        item["cook"] = item[config.COOK_LEVEL]
        if pd.notna(row["exam_effect"]) and fid in known:
            item["calendar_effect"] = {
                "label": "Exam day",
                "delta": int(round(row["exam_effect"])),
            }
        # WHEN to cook: split the portions to cook by the dish's selling pattern
        item["schedule"] = make_schedule(
            item["cook"],
            shares_for(profiles, fid, int(cal["is_class_day"])),
            item["prep_minutes"],
        )
        if log and not sold:
            inputs = {
                c: (None if pd.isna(row[c]) else round(float(row[c]), 3))
                for c in config.NUMERIC_FEATURES
            }
            inputs["weekday"] = row["weekday"]
            db.log_prediction(
                con,
                day.strftime("%Y-%m-%d"),
                fid,
                inputs,
                item["forecast"],
                lower,
                upper,
                item["method"],
                meta["version"],
            )
    return sorted(
        results, key=lambda r: -(r["forecast"] if r["forecast"] is not None else -1)
    )
