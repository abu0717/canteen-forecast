"""Make a SYNTHETIC (fake) dataset in the exact layout of the data template,
sheets "KFC Data" and "Our Features", so the whole system can be built and
tested before the real canteen data is collected.

!!! This data is made up. Replace it with the real records (scripts/import_excel.py
!!! --replace) and never present results on it as real results.

What is built in, so the model has something real-looking to learn:
weekday pattern, class days vs weekends/summer, holidays, exam weeks (+20%),
rain (+15%), a dish that sells more in hot weather, promo discounts,
a new dish added in October, sold-out days (the kitchen cooked too little),
order times with lunch and evening peaks (different per dish and on days without classes),
two closed days (Navruz), and a few typos (a number entered 10x too big).

Usage:  python scripts/generate_sample_data.py
"""
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "sample" / "KFC_sample_SYNTHETIC.xlsx"
rng = np.random.default_rng(42)          # fixed seed: same file every time

START, END = date(2026, 1, 12), date(2026, 12, 7)
DISHES = [  # food_id, food_name, portions on a normal class day, first day on the menu
    ("D01", "Zinger Burger", 60, START),
    ("D02", "Twister", 45, START),
    ("D03", "Chicken Basket", 35, START),
    ("D04", "Hot Wings", 30, START),
    ("D05", "Rice Bowl", 25, START),
    ("D06", "Chicken Plov Box", 40, date(2026, 10, 19)),
]
WEEKDAY_FACTOR = [1.05, 1.0, 1.0, 1.05, 1.15, 0.6, 0.35]          # Mon .. Sun
HOLIDAYS = {date(2026, 1, 1), date(2026, 3, 8), date(2026, 3, 20), date(2026, 3, 21),
            date(2026, 5, 9), date(2026, 5, 27), date(2026, 9, 1), date(2026, 10, 1)}
CLOSED = {date(2026, 3, 21), date(2026, 3, 22)}
EXAMS = [(date(2026, 1, 12), date(2026, 1, 25)), (date(2026, 3, 9), date(2026, 3, 15)),
         (date(2026, 5, 25), date(2026, 6, 14)), (date(2026, 10, 26), date(2026, 11, 1))]
SUMMER = (date(2026, 6, 20), date(2026, 8, 31))
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def calendar_row(d: date) -> dict:
    day_of_year = d.timetuple().tm_yday
    temperature = 14 - 14 * np.cos(2 * np.pi * (day_of_year - 15) / 365) + rng.normal(0, 3)
    rainy_month = d.month in (2, 3, 4, 11, 12)
    rain = round(float(rng.gamma(2, 3)), 1) if rng.random() < (0.35 if rainy_month else 0.08) else 0.0
    holiday = d in HOLIDAYS
    summer = SUMMER[0] <= d <= SUMMER[1]
    return {"date": d, "weekday": WEEKDAYS[d.weekday()], "is_holiday": int(holiday),
            "is_exam_week": int(any(a <= d <= b for a, b in EXAMS)),
            "is_class_day": int(d.weekday() < 6 and not holiday and not summer),
            "temperature": round(float(temperature), 1), "rain": rain}


# When orders happen: peaks (minute of the day, spread in minutes) and how much
# of a dish's sales fall in each peak. Lunch is the main peak; hot wings sell in
# the evening, the rice bowl at lunch. Without classes people eat later.
PEAKS = [(10 * 60, 30), (12 * 60 + 45, 45), (15 * 60 + 30, 60), (18 * 60 + 30, 50)]
PEAK_WEIGHTS = {"D04": [0.03, 0.25, 0.20, 0.52], "D05": [0.05, 0.60, 0.15, 0.20]}
DEFAULT_WEIGHTS = [0.08, 0.45, 0.17, 0.30]
NO_CLASS_WEIGHTS = [0.03, 0.35, 0.22, 0.40]


def order_minute(fid: str, class_day: int) -> int:
    """Random minute of the day for one order, between 09:00 and 21:00."""
    weights = PEAK_WEIGHTS.get(fid, DEFAULT_WEIGHTS) if class_day else NO_CLASS_WEIGHTS
    centre, spread = PEAKS[rng.choice(len(PEAKS), p=weights)]
    return int(np.clip(rng.normal(centre, spread), 9 * 60, 21 * 60 - 1))


def day_demand(cal: dict, fid: str, base: int, since: date, d: date, discount: float) -> float:
    """Expected number of portions students WANT (true demand)."""
    mu = base * WEEKDAY_FACTOR[d.weekday()]
    mu *= 1.0 if cal["is_class_day"] else 0.45
    mu *= 0.75 if cal["is_holiday"] else 1.0
    mu *= 1.2 if cal["is_exam_week"] else 1.0
    mu *= 1.15 if cal["rain"] > 0 else 1.0
    if fid == "D05":                                     # rice bowl sells more in the heat
        mu *= 1 + 0.015 * (cal["temperature"] - 15)
    if fid == "D06":                                     # new dish: demand ramps up
        mu *= min(1.0, 0.5 + (d - since).days / 30)
    return mu * (1 + 2.0 * discount)


def main():
    calendar, orders = [], []
    d = START
    while d <= END:
        cal = calendar_row(d)
        calendar.append(cal)
        promo = rng.choice([x[0] for x in DISHES]) if rng.random() < 0.08 else None
        for fid, name, base, since in DISHES:
            if d < since:
                continue
            if d in CLOSED:
                orders.append({"date_time": f"{d} 00:00:00", "food_id": fid, "food_name": name,
                               "quantity": 0, "discount": 0, "order_type": "", "sold_out": 0,
                               "prepared": 0, "waste": 0, "store_closed": 1})
                continue
            discount = float(rng.choice([0.1, 0.2])) if fid == promo else 0.0
            mu = day_demand(cal, fid, base, since, d, discount)
            demand = int(rng.poisson(max(mu, 1) * rng.lognormal(0, 0.12)))
            prepared = max(int(round(mu * rng.uniform(0.95, 1.35))), 5)   # kitchen's own guess
            sold = min(demand, prepared)            # cannot sell more than was cooked
            sold_out, waste = int(demand >= prepared), prepared - sold
            if rng.random() < 0.002:                # rare typo, for error analysis to find
                sold *= 10
            while sold > 0:                         # split the day into orders of 1-3 portions
                q = int(min(sold, rng.choice([1, 1, 1, 2, 2, 3])))
                t = pd.Timestamp(d) + pd.Timedelta(minutes=order_minute(fid, cal["is_class_day"]))
                orders.append({"date_time": t.strftime("%Y-%m-%d %H:%M:%S"), "food_id": fid,
                               "food_name": name, "quantity": q, "discount": discount,
                               "order_type": str(rng.choice(["dine_in", "takeaway", "delivery"],
                                                            p=[0.6, 0.3, 0.1])),
                               "sold_out": sold_out, "prepared": prepared, "waste": waste,
                               "store_closed": 0})
                sold -= q
        d += timedelta(days=1)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT) as xw:
        pd.DataFrame(orders).sort_values("date_time").to_excel(xw, sheet_name="KFC Data", index=False)
        pd.DataFrame(calendar).to_excel(xw, sheet_name="Our Features", index=False)
    print(f"SYNTHETIC data written to {OUT}: {len(orders)} order rows, {len(calendar)} days")


if __name__ == "__main__":
    main()
