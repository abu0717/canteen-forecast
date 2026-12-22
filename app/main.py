"""FastAPI web app for the canteen manager.

Pages (HTML)                     API (JSON)
  /            tomorrow's forecast   /api/forecast?date=YYYY-MM-DD
  /enter       enter today's sales   /health
  /calendar    holiday/exam flags
  /dishes      cooking time per dish (for the schedule)
  /summary     weekly forecast vs actual
  /monitoring  live vs offline metric, drift
  /privacy     what the service logs and why

Run locally:   uvicorn app.main:app --reload
"""

import secrets
from datetime import timedelta
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from canteen import config, dashboard, db, registry
from canteen.features import WEEKDAYS, default_calendar_row
from canteen.forecast import active_dishes, forecast_day, last_sales_day
from canteen.validation import check_day_entry, parse_forecast_date, parse_int

HERE = Path(__file__).parent
app = FastAPI(title="Canteen Demand Forecaster")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")
security = HTTPBasic(auto_error=False)
con = db.connect()

# ---------------------------------------------------------------- model loading
# The model is loaded once and reloaded only when registry.json changes, so
# promote.py / a rollback takes effect without restarting the app.
_cache = {"key": None, "model": None, "meta": None}


def live_model():
    reg_file = config.MODELS_DIR / "registry.json"
    key = reg_file.stat().st_mtime if reg_file.exists() else None
    if key != _cache["key"]:
        _cache["model"], _cache["meta"] = registry.load_live()
        _cache["key"] = key
    if _cache["model"] is None:
        raise HTTPException(
            503,
            "No model released yet. Run: python train.py --version v1 --evaluate-test",
        )
    return _cache["model"], _cache["meta"]


def manager(creds: HTTPBasicCredentials | None = Depends(security)):
    """Password check for the pages that change data. Without MANAGER_PASSWORD
    set (local development) the pages are open and show a warning."""
    if not config.MANAGER_PASSWORD:
        return "dev"
    ok = creds is not None and secrets.compare_digest(
        creds.password, config.MANAGER_PASSWORD
    )
    if not ok:
        raise HTTPException(
            401, "Manager password needed", headers={"WWW-Authenticate": "Basic"}
        )
    return creds.username


def today():
    return db.now_local().date()


def is_stale(day) -> bool:
    """True when sales of the last days are missing, so the forecast uses old numbers.
    The newest usable day is day-2 (one more is allowed for a Sunday)."""
    last = last_sales_day(con)
    return last is not None and last < day - timedelta(days=3)


def render(request, name, **ctx):
    try:
        _, meta = live_model()
    except HTTPException:  # no model yet: pages still render, showing version "none"
        meta = None
    return templates.TemplateResponse(
        request,
        name,
        {
            "version": meta["version"] if meta else "none",
            "dev_mode": not config.MANAGER_PASSWORD,
            "page": request.url.path,
            "now": db.now_local(),  # for the date and greeting in the banner
            # changes whenever style.css changes, so browsers never use an old cached copy
            "css_version": int((HERE / "static" / "style.css").stat().st_mtime),
            **ctx,
        },
    )  # page: which nav tab to highlight


# ---------------------------------------------------------------- forecast


@app.get("/", response_class=HTMLResponse)
def forecast_page(request: Request, date: str | None = None):
    day, error = parse_forecast_date(date, today())
    if error:
        return render(
            request,
            "forecast.html",
            error=error,
            items=[],
            day=None,
            cal=None,
            days=[today() + timedelta(days=i) for i in range(0, 7)],
        )
    model, meta = live_model()
    items = forecast_day(con, model, meta, pd.Timestamp(day))
    cal = dict(
        con.execute(
            "SELECT * FROM calendar WHERE date=?", (day.isoformat(),)
        ).fetchone()
    )
    with_numbers = [i for i in items if i["forecast"] is not None]
    sold = [
        i["sold"] for i in items if i["sold"] is not None
    ]  # empty until sales are entered
    total_expected = sum(i["forecast"] for i in with_numbers)
    dash = dashboard.build(con, day, total_expected)  # numbers for the 3 cards at the top
    return render(
        request,
        "forecast.html",
        items=items,
        day=day,
        cal=cal,
        error=None,
        cv_mae=meta["cv_mae"],
        days=[today() + timedelta(days=i) for i in range(0, 7)],
        total_expected=total_expected,
        dash=dash,
        chart=dashboard.sales_chart(dash, day, total_expected),
        top_dishes=with_numbers[:3],
        live_mae=live_mae(),
        total_low=sum(i["lower"] for i in with_numbers),
        total_high=sum(i["upper"] for i in with_numbers),
        closed=day.weekday() == 6,
        cook_level=config.COOK_LEVEL,
        last_sales=last_sales_day(con),
        stale=is_stale(day),
        is_today=day == today(),
        total_sold=sum(sold) if sold else None,
        n_warnings=sum(1 for i in items if i["warnings"]),
    )


@app.get("/api/forecast")
def api_forecast(date: str | None = None):
    day, error = parse_forecast_date(date, today())
    if error:
        return JSONResponse({"error": error}, status_code=400)
    model, meta = live_model()
    return {
        "date": day.isoformat(),
        "model_version": meta["version"],
        "forecasts": forecast_day(con, model, meta, pd.Timestamp(day)),
    }


@app.get("/health")
def health():
    reg = registry.read_registry()
    return {"status": "ok", "live_model": reg["live"], "db": str(config.DB_PATH.name)}


# ---------------------------------------------------------------- data entry


def usual_sales(food_id: str, day) -> float | None:
    """Median of the last 4 same-weekday sales: the 'usual' value for the 10x check."""
    rows = con.execute(
        """SELECT SUM(quantity) q FROM sales WHERE food_id=? AND store_closed=0
             AND substr(date_time,1,10) IN (?,?,?,?) GROUP BY substr(date_time,1,10)""",
        (food_id, *[(day - timedelta(days=7 * k)).isoformat() for k in range(1, 5)]),
    ).fetchall()
    return float(pd.Series([r["q"] for r in rows]).median()) if rows else None


@app.get("/enter", response_class=HTMLResponse)
def enter_form(request: Request, date: str | None = None, user=Depends(manager)):
    day = pd.Timestamp(date).date() if date else today()
    dishes = active_dishes(con, pd.Timestamp(day)).to_dict("records")
    return render(
        request,
        "enter.html",
        day=day,
        dishes=dishes,
        values={},
        errors=[],
        warnings=[],
        saved=False,
    )


@app.post("/enter", response_class=HTMLResponse)
async def enter_submit(request: Request, user=Depends(manager)):
    form = await request.form()
    errors, warnings, rows = [], [], []
    try:
        day = pd.Timestamp(form.get("date", "")).date()
    except ValueError:
        day = None
    if day is None or pd.isna(day) or day > today():
        errors.append("Date must be today or a past day")
        day = today()
    dishes = active_dishes(con, pd.Timestamp(day)).to_dict("records")
    new_id, new_name = (
        form.get("new_food_id", "").strip(),
        form.get("new_food_name", "").strip(),
    )
    if new_id:
        dishes.append({"food_id": new_id, "food_name": new_name or new_id})
    for d in dishes:
        fid = d["food_id"]
        if not form.get(f"q_{fid}", "").strip() and fid != new_id:
            continue  # dish left empty: handled after the checks
        vals, e, w = check_day_entry(
            d["food_name"],
            form.get(f"q_{fid}"),
            form.get(f"p_{fid}"),
            form.get(f"w_{fid}"),
            form.get(f"s_{fid}") == "on",
            usual_sales(fid, day),
        )
        errors += e
        warnings += w
        rows.append((d, vals))
    if not rows and not errors:
        errors.append("Enter the portions sold for at least one dish")
    if errors or (warnings and form.get("confirm") != "on"):
        return render(
            request,
            "enter.html",
            day=day,
            dishes=dishes,
            values=dict(form),
            errors=errors,
            warnings=warnings,
            saved=False,
        )
    for d, v in rows:
        db.save_day_total(
            con,
            day.isoformat(),
            d["food_id"],
            d["food_name"],
            v["quantity"],
            v["sold_out"],
            v["prepared"],
            v["waste"],
        )
    # a dish left empty sold nothing: save 0, unless the day already has a number for it
    entered = {d["food_id"] for d, _ in rows}
    for d in dishes:
        if d["food_id"] not in entered and not db.has_sales(
            con, day.isoformat(), d["food_id"]
        ):
            db.save_day_total(
                con, day.isoformat(), d["food_id"], d["food_name"], 0, False, None, None
            )
    return render(
        request,
        "enter.html",
        day=day,
        dishes=active_dishes(con, pd.Timestamp(day)).to_dict("records"),
        values={},
        errors=[],
        warnings=[],
        saved=len(rows),
    )


@app.get("/dishes", response_class=HTMLResponse)
def dishes_form(request: Request, user=Depends(manager)):
    return render(request, "dishes.html", dishes=dish_rows(), errors=[], saved=False)


@app.post("/dishes", response_class=HTMLResponse)
async def dishes_submit(request: Request, user=Depends(manager)):
    """Save the cooking time of each dish (whole minutes, 0-480)."""
    form = await request.form()
    errors, values = [], {}
    for d in db.dishes(con).to_dict("records"):
        minutes = parse_int(form.get(f"m_{d['food_id']}"), d["food_name"], errors)
        if minutes is not None and minutes > 480:
            errors.append(f"{d['food_name']}: {minutes} minutes is more than 8 hours")
        elif minutes is not None:
            values[d["food_id"]] = minutes
    if not errors:
        for fid, minutes in values.items():
            db.set_prep_minutes(con, fid, minutes)
    return render(
        request, "dishes.html", dishes=dish_rows(), errors=errors, saved=not errors
    )


def dish_rows():
    prep = db.prep_minutes(con)
    return [
        {**d, "prep_minutes": prep.get(d["food_id"], config.DEFAULT_PREP_MINUTES)}
        for d in db.dishes(con).to_dict("records")
    ]


@app.get("/calendar", response_class=HTMLResponse)
def calendar_form(request: Request, user=Depends(manager)):
    rows = []
    for i in range(0, 8):
        d = today() + timedelta(days=i)
        r = con.execute(
            "SELECT * FROM calendar WHERE date=?", (d.isoformat(),)
        ).fetchone()
        rows.append(dict(r) if r else default_calendar_row(d))
    return render(request, "calendar.html", rows=rows)


@app.post("/calendar")
async def calendar_submit(request: Request, user=Depends(manager)):
    form = await request.form()
    for i in range(0, 8):
        d = today() + timedelta(days=i)
        key = d.isoformat()
        old = con.execute(
            "SELECT temperature, rain, wind FROM calendar WHERE date=?", (key,)
        ).fetchone()
        db.upsert_calendar(
            con,
            {
                "date": key,
                "weekday": WEEKDAYS[d.weekday()],
                "is_holiday": int(form.get(f"h_{key}") == "on"),
                "is_exam_week": int(form.get(f"e_{key}") == "on"),
                "is_class_day": int(form.get(f"c_{key}") == "on"),
                "temperature": old["temperature"] if old else None,
                "rain": old["rain"] if old else None,
                "wind": old["wind"] if old else None,
            },
        )
    return RedirectResponse("/calendar", status_code=303)


# ---------------------------------------------------------------- reports


def live_mae() -> float | None:
    """Average error of the saved forecasts that have real sales, or None."""
    log = labelled_log()
    return round(log["abs_error"].mean(), 2) if len(log) else None


def labelled_log() -> pd.DataFrame:
    """Latest forecast per (day, dish) that has a real value, for summary and monitoring."""
    log = db.prediction_log(con)
    log = log.dropna(subset=["label"])
    if log.empty:
        return log
    log = log.sort_values("id").groupby(["target_date", "food_id"]).tail(1)
    log["abs_error"] = (log["prediction"] - log["label"]).abs()
    return log


@app.get("/summary", response_class=HTMLResponse)
def summary(request: Request):
    log = labelled_log()
    end = today()
    start = end - timedelta(days=7)
    week = (
        log[
            (log["target_date"] >= start.isoformat())
            & (log["target_date"] <= end.isoformat())
        ]
        if len(log)
        else log
    )
    names = db.dishes(con).set_index("food_id")["food_name"].to_dict()
    per_dish = []
    if len(week):
        for fid, g in week.groupby("food_id"):
            per_dish.append(
                {
                    "dish": names.get(fid, fid),
                    "days": len(g),
                    "forecast": int(g["prediction"].sum()),
                    "actual": int(g["label"].sum()),
                    "mae": round(g["abs_error"].mean(), 1),
                    "under": int((g["label"] > g["upper"]).sum()),
                    "over": int((g["label"] < g["lower"]).sum()),
                }
            )
    sales = db.daily_sales(con)
    recent = sales[sales["date"] >= pd.Timestamp(start)]
    return render(
        request,
        "summary.html",
        start=start,
        end=end,
        rows=per_dish,
        sold_out_days=int(recent["sold_out"].sum()),
        waste=int(recent["waste"].fillna(0).sum()),
    )


@app.get("/monitoring", response_class=HTMLResponse)
def monitoring(request: Request):
    _, meta = live_model()
    log = db.prediction_log(con)
    lab = labelled_log()
    daily = (
        lab.groupby("target_date")["abs_error"].mean().round(2).reset_index()
        if len(lab)
        else pd.DataFrame(columns=["target_date", "abs_error"])
    )
    counts = (
        log.groupby(log["time"].str[:10]).size().rename("n").reset_index()
        if len(log)
        else pd.DataFrame(columns=["time", "n"])
    )
    odd = log[log["method"] != "model"] if len(log) else log
    temp_lo, temp_hi = meta["feature_ranges"]["tavg"]
    temps = (
        log["input"].str.extract(r'"tavg": ([-\d.]+)')[0].astype(float)
        if len(log)
        else pd.Series()
    )
    out_of_range = (
        int(((temps < temp_lo - 3) | (temps > temp_hi + 3)).sum()) if len(log) else 0
    )
    return render(
        request,
        "monitoring.html",
        meta=meta,
        daily=daily.to_dict("records"),
        live_mae=round(lab["abs_error"].mean(), 2) if len(lab) else None,
        n_labelled=len(lab),
        counts=counts.to_dict("records"),
        n_logged=len(log),
        fallbacks=len(odd),
        out_of_range=out_of_range,
        chart=mae_chart(daily, meta["cv_mae"]),
        history=registry.read_registry()["history"],
    )


def mae_chart(daily: pd.DataFrame, offline: float) -> str:
    """Inline SVG line chart: live MAE per day, with the offline CV MAE as a dashed
    reference line. Hover a dot to see its day and value."""
    if len(daily) < 2:
        return ""
    w, h = 960, 280
    left, right, top_pad, bottom = 44, 16, 16, 34
    step = next(
        s
        for s in (1, 2, 5, 10, 20, 50, 100)
        if max(daily["abs_error"].max(), offline) / s <= 5
    )
    y_max = step * (int(max(daily["abs_error"].max(), offline) // step) + 1)

    def x(i):
        return left + i * (w - left - right) / (len(daily) - 1)

    def y(v):
        return h - bottom - v / y_max * (h - top_pad - bottom)

    grid = "".join(
        f'<line x1="{left}" y1="{y(v):.1f}" x2="{w - right}" y2="{y(v):.1f}" class="grid"/>'
        f'<text x="{left - 8}" y="{y(v) + 4:.1f}" text-anchor="end" class="lbl">{v}</text>'
        for v in range(0, y_max + 1, step)
    )
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(daily["abs_error"]))
    dots = "".join(
        f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="5" class="dot">'
        f"<title>{d}: off by {v} portions on average</title></circle>"
        for i, (d, v) in enumerate(zip(daily["target_date"], daily["abs_error"]))
    )
    n = len(daily) - 1
    ticks = "".join(
        f'<text x="{x(i):.1f}" y="{h - 10}" text-anchor="{a}" class="lbl">'
        f"{pd.Timestamp(daily['target_date'].iloc[i]):%d %b}</text>"
        for i, a in [(0, "start"), (n // 2, "middle"), (n, "end")]
    )
    return f"""<svg viewBox="0 0 {w} {h}" class="chart" role="img"
      aria-label="Live MAE per day compared with the offline CV MAE of {offline}">
      {grid}
      <line x1="{left}" y1="{y(offline):.1f}" x2="{w - right}" y2="{y(offline):.1f}" class="ref"/>
      <polyline points="{pts}" class="line"/>{dots}{ticks}</svg>"""


@app.get("/privacy", response_class=HTMLResponse)
def privacy(request: Request):
    return render(request, "privacy.html")
