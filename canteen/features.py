"""Feature building, shared by train.py and the app, so training and serving
compute features the same way. The features are the ones from the notebook
(notebook/canteen_demand_forecast.ipynb, section 6).

Timing rule: the forecast for day D is made on the afternoon of day D-1, when
D-1's sales are not complete yet. So sales features only use days up to D-2.

    lag_7            portions sold on D-7 (same weekday last week)
    avg_4_weekdays   mean of D-7, D-14, D-21, D-28
    avg_7_days       mean over D-8 .. D-2
    avg_28_days      mean over D-29 .. D-2
    total_7_days     all main dishes together, mean per day over D-8 .. D-2

An open day is Monday to Saturday with at least one dish sold. On an open day a
dish without sales counts as 0; on a closed day it is unknown (NaN), never 0.
"""

import numpy as np
import pandas as pd

from . import academic, config

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def to_flag(s: pd.Series) -> pd.Series:
    """Spreadsheet yes/no -> 1/0. Accepts 1/0, TRUE/FALSE, yes/no, ha/yo'q."""
    yes = {"1", "true", "yes", "y", "ha"}
    return (
        s.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\.0$", "", regex=True)
        .isin(yes)
        .astype(int)
    )


def default_calendar_row(day) -> dict:
    """Calendar row for a day the manager has not edited: dates from the academic calendar."""
    day = pd.Timestamp(day).normalize()
    holiday = (day.month, day.day) in config.FIXED_HOLIDAYS or day.strftime(
        "%Y-%m-%d"
    ) in config.EXTRA_HOLIDAYS
    return {
        "date": day.strftime("%Y-%m-%d"),
        "weekday": WEEKDAYS[day.weekday()],
        "is_holiday": int(holiday),
        "is_exam_week": int(day in academic.EXAM),
        "is_class_day": int(
            day.weekday() < 6 and not holiday and day not in academic.BREAK
        ),
        "temperature": None,
        "rain": None,
        "wind": None,
    }


def clean_calendar(cal: pd.DataFrame) -> pd.DataFrame:
    cal = cal.copy()
    cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()
    for c in ["is_holiday", "is_exam_week", "is_class_day"]:
        cal[c] = to_flag(cal[c])
    for c in ["temperature", "rain", "wind"]:
        cal[c] = pd.to_numeric(cal[c], errors="coerce") if c in cal else np.nan
    return cal.drop_duplicates("date", keep="last")


def full_calendar(calendar: pd.DataFrame, dates) -> pd.DataFrame:
    """The saved calendar rows, plus default rows for days that are not saved."""
    known = clean_calendar(calendar) if len(calendar) else None
    missing = sorted(set(dates) - (set(known["date"]) if known is not None else set()))
    parts = [known] if known is not None else []
    if missing:
        parts.append(
            clean_calendar(pd.DataFrame([default_calendar_row(d) for d in missing]))
        )
    return pd.concat(parts, ignore_index=True)


def build_features(
    daily: pd.DataFrame, calendar: pd.DataFrame, forecast_day=None
) -> pd.DataFrame:
    """One row per (day, dish) for every dish on the menu.

    forecast_day=None -> every open day in the history (training rows, with the label).
    forecast_day=date -> the rows of that one day, to forecast (no label).

    "On the menu" = sold at least once in D-29 .. D-2 (only the past is used).
    """
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
    daily = daily[(daily["store_closed"] == 0) & (daily["date"].dt.dayofweek != 6)]
    names = daily.groupby("food_id")["food_name"].last()

    # tables: rows = days, columns = dishes
    sold = daily[daily["quantity"] > 0]
    open_days = pd.DatetimeIndex(sorted(sold["date"].unique()))
    qty = (
        sold.pivot_table(
            index="date", columns="food_id", values="quantity", aggfunc="sum"
        )
        .reindex(open_days)
        .fillna(0)
    )
    price = (
        sold.dropna(subset=["price"])
        .pivot_table(index="date", columns="food_id", values="price")
        .reindex(index=open_days, columns=qty.columns)
    )
    for dish, first in sold.groupby("food_id")["date"].min().items():
        qty.loc[qty.index < first, dish] = np.nan  # not on the menu yet

    days = (
        open_days
        if forecast_day is None
        else pd.DatetimeIndex([pd.Timestamp(forecast_day).normalize()])
    )
    every_day = pd.date_range(qty.index.min(), max(qty.index.max(), days.max()))
    q = qty.reindex(every_day)  # every calendar day, so shift(7) is the same weekday
    known = q.shift(2)  # the latest complete day is D-2
    same_weekday = [q.shift(7 * k) for k in (1, 2, 3, 4)]
    total = q.sum(axis=1, min_count=1)
    tables = {
        "lag_7": q.shift(7),
        "avg_4_weekdays": sum(t.fillna(0) for t in same_weekday)
        / sum(t.notna() for t in same_weekday).replace(0, np.nan),
        "avg_7_days": known.rolling(7, min_periods=1).mean(),
        "avg_28_days": known.rolling(28, min_periods=1).mean(),
        "price": price.reindex(every_day).ffill().shift(2),
    }
    X = pd.concat(
        {k: t.loc[days].stack(future_stack=True) for k, t in tables.items()}, axis=1
    )
    X.index.names = ["date", "food_id"]
    X = X.reset_index()
    X = X[X["avg_28_days"] > 0].copy()

    # last week was closed, or the dish is new: fall back to a longer average
    X["avg_7_days"] = X["avg_7_days"].fillna(X["avg_28_days"])
    X["avg_4_weekdays"] = X["avg_4_weekdays"].fillna(X["avg_7_days"])
    X["lag_7"] = X["lag_7"].fillna(X["avg_4_weekdays"])
    X["total_7_days"] = (
        X["date"]
        .map(total.shift(2).rolling(7, min_periods=1).mean())
        .fillna(total.mean())
    )

    # calendar: exam weeks and weather from the database (the manager can edit them),
    # the other periods from canteen/academic.py
    X = X.merge(
        full_calendar(calendar, days)[
            [
                "date",
                "is_holiday",
                "is_exam_week",
                "is_class_day",
                "temperature",
                "rain",
                "wind",
            ]
        ],
        on="date",
        how="left",
    )
    X = X.rename(
        columns={
            "is_exam_week": "exam",
            "temperature": "tavg",
            "rain": "prcp",
            "wind": "wspd",
        }
    )
    for name, day_set in [
        ("pre_exam", academic.PRE_EXAM),
        ("break", academic.BREAK),
        ("resit", academic.RESIT),
        ("admin_weeks", academic.ADMIN),
    ]:
        X[name] = X["date"].isin(list(day_set)).astype(int)
    X["break_7d_ago"] = (
        (X["date"] - pd.Timedelta(days=7)).isin(list(academic.BREAK)).astype(int)
    )
    X["days_into_semester"] = X["date"].map(academic.days_into_semester)
    X["weekday"] = X["date"].dt.dayofweek.map(dict(enumerate(WEEKDAYS)))
    X["dish"] = X["food_id"].map(names)
    for c in config.NUMERIC_FEATURES:
        X[c] = X[c].astype(float)

    if forecast_day is None:
        X[config.TARGET] = [qty.at[d, f] for d, f in zip(X["date"], X["food_id"])]
        flags = daily.groupby(["date", "food_id"])["sold_out"].max()
        X["sold_out"] = [
            int(flags.get((d, f), 0)) for d, f in zip(X["date"], X["food_id"])
        ]
    return X.sort_values(["date", "dish"]).reset_index(drop=True)
