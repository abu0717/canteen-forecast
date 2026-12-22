"""Numbers for the three cards at the top of the forecast page.

Only reads the database: no model, no training. Every number is a sum or an
average of sales that really happened, or of forecasts that were saved.
"""
import pandas as pd

from . import db
from .features import WEEKDAYS
from .schedule import learn_profiles


def daily_totals(con) -> pd.Series:
    """All main dishes together, portions per open day (Mon-Sat)."""
    daily = db.daily_sales(con)
    daily = daily[(daily["store_closed"] == 0) & (daily["date"].dt.dayofweek != 6)]
    return daily.groupby("date")["quantity"].sum()


def saved_forecast_totals(con) -> pd.Series:
    """Forecast for all dishes together, per day, as it was saved BEFORE the day.
    If a dish was forecast several times, the last forecast counts."""
    log = db.prediction_log(con)
    if log.empty:
        return pd.Series(dtype=float)
    last = log.sort_values("id").groupby(["target_date", "food_id"]).tail(1)
    totals = last.groupby("target_date")["prediction"].sum()
    totals.index = pd.to_datetime(totals.index)
    return totals


def build(con, day, total_expected: int) -> dict:
    day = pd.Timestamp(day)
    totals = daily_totals(con)
    past = totals[totals.index < day]

    # card 1: compare with the same weekday last week
    last_week = totals.get(day - pd.Timedelta(days=7))

    # card 2: the last 14 open days, plus the forecasts that were saved for them
    recent = past.tail(14)
    saved = saved_forecast_totals(con)
    saved = saved[saved.index.isin(recent.index)]

    # card 3: average sales per weekday over the last 8 weeks
    weeks = past[past.index >= day - pd.Timedelta(weeks=8)]
    by_weekday = weeks.groupby(weeks.index.dayofweek).mean()
    lunch = learn_profiles(con).get(("_all", 1))          # share of sales per meal period, class days

    return {
        "last_week": None if last_week is None else int(last_week),
        "vs_last_week": None if not last_week else round(100 * (total_expected / last_week - 1)),
        "recent": [(d, int(v)) for d, v in recent.items()],
        "saved": {d: int(round(v)) for d, v in saved.items()},
        "weekdays": [(WEEKDAYS[i], round(float(by_weekday.get(i, 0)))) for i in range(6)],
        "lunch_share": None if lunch is None else round(100 * lunch[1]),
    }


def sales_chart(dash: dict, day, expected: int) -> str:
    """Inline SVG: real daily totals (grey line), saved forecasts (purple dots)
    and the forecast for the chosen day (purple dot at the end)."""
    points = dash["recent"]
    if len(points) < 2:
        return ""
    w, h, left, right, top, bottom = 560, 300, 12, 12, 30, 40
    values = [v for _, v in points] + [expected] + list(dash["saved"].values())
    y_max = max(values) * 1.1 or 1
    n = len(points)                                      # the chosen day is drawn at position n

    def x(i):
        return left + i * (w - left - right) / n

    def y(v):
        return h - bottom - v / y_max * (h - top - bottom)

    line = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, (_, v) in enumerate(points))
    dots = "".join(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="5" class="c-sold"><title>{d:%a %d %b}: {v} sold</title></circle>'
                   for i, (d, v) in enumerate(points))
    saved = "".join(f'<circle cx="{x(i):.1f}" cy="{y(dash["saved"][d]):.1f}" r="8" class="c-saved">'
                    f'<title>{d:%a %d %b}: forecast {dash["saved"][d]}</title></circle>'
                    for i, (d, _) in enumerate(points) if d in dash["saved"])
    end = (f'<line x1="{x(n - 1):.1f}" y1="{y(points[-1][1]):.1f}" x2="{x(n):.1f}" y2="{y(expected):.1f}" class="c-next"/>'
           f'<line x1="{x(n):.1f}" y1="{top - 8}" x2="{x(n):.1f}" y2="{h - bottom}" class="c-guide"/>'
           f'<circle cx="{x(n):.1f}" cy="{y(expected):.1f}" r="10" class="c-forecast"><title>forecast {expected}</title></circle>')
    labels = (f'<text x="{x(0):.1f}" y="{h - 8}" class="c-lbl">{points[0][0]:%d %b}</text>'
              f'<text x="{x(n):.1f}" y="{h - 8}" text-anchor="end" class="c-lbl">{pd.Timestamp(day):%d %b}</text>')
    return (f'<svg viewBox="0 0 {w} {h}" class="spark" role="img" aria-label="Portions sold per day in the last '
            f'{n} open days, and the forecast of {expected} for the chosen day">'
            f'<line x1="{left}" y1="{h - bottom}" x2="{w - right}" y2="{h - bottom}" class="c-axis"/>'
            f'<polyline points="{line}" class="c-line"/>{dots}{saved}{end}{labels}</svg>')
