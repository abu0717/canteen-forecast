"""Cooking schedule: WHEN to cook each dish.

The daily model says HOW MANY portions to cook. Here that number is split into
meal periods (config.SLOTS) by the dish's past selling pattern:

    share of a slot = portions sold in that slot / all portions sold   (from past orders)
    batch           = portions to cook tomorrow x share                 (rounded, sums to the total)
    start cooking   = slot start - the dish's prep time                 (dish_settings table)

Patterns are learned separately for class days and other days (weekends,
holidays, summer), because students eat at different times when there are no classes.
Only orders with a real time are used: rows entered on the form as daily
totals have no time and are skipped.

Smoothing: a dish with few orders (e.g. a new dish) leans on the pattern of all
dishes together, with the weight of PROFILE_PRIOR_ORDERS imaginary orders:
    share = (dish portions in slot + prior x all-dish share) / (dish portions + prior)
"""
from datetime import datetime, timedelta

import pandas as pd

from . import config

SLOT_STARTS = [s[1] for s in config.SLOTS]


def slot_of(hhmm: pd.Series) -> pd.Series:
    """'12:35' -> index of its slot. Orders before the first slot count in the
    first one, orders after the last slot in the last one."""
    idx = pd.Series(0, index=hhmm.index)
    for i, start in enumerate(SLOT_STARTS):
        idx[hhmm >= start] = i
    return idx


def learn_profiles(con) -> dict:
    """{(food_id or '_all', class_day 0/1): [share per slot]} from past orders."""
    orders = pd.read_sql_query(
        """SELECT s.food_id, substr(s.date_time, 12, 5) AS hhmm, s.quantity,
                  COALESCE(c.is_class_day, 1) AS class_day
           FROM sales s LEFT JOIN calendar c ON c.date = substr(s.date_time, 1, 10)
           WHERE s.store_closed = 0 AND s.quantity > 0 AND s.order_type != 'daily_total'""", con)
    n = len(config.SLOTS)
    profiles = {}
    if orders.empty:
        return profiles
    orders["slot"] = slot_of(orders["hhmm"])
    counts = orders.groupby(["food_id", "class_day", "slot"])["quantity"].sum()
    overall = orders.groupby(["class_day", "slot"])["quantity"].sum()

    for class_day in (0, 1):
        if class_day not in overall.index.get_level_values(0):
            continue
        tot = overall[class_day].reindex(range(n), fill_value=0)
        all_share = [float(x) for x in tot / tot.sum()]
        profiles[("_all", class_day)] = all_share
        for fid in orders["food_id"].unique():
            c = counts.get((fid, class_day))
            c = (c if c is not None else pd.Series(dtype=float)).reindex(range(n), fill_value=0)
            k = config.PROFILE_PRIOR_ORDERS
            profiles[(fid, class_day)] = [float((c[i] + k * all_share[i]) / (c.sum() + k)) for i in range(n)]
    return profiles


def shares_for(profiles: dict, food_id: str, class_day: int) -> list[float]:
    for key in [(food_id, class_day), ("_all", class_day), ("_all", 1 - class_day)]:
        if key in profiles:
            return profiles[key]
    return [1 / len(config.SLOTS)] * len(config.SLOTS)        # no order times at all yet


def split_portions(total: int, shares: list[float]) -> list[int]:
    """Round total x shares to whole portions that still add up to total
    (largest remainder: the slots with the biggest leftovers get the extra portions)."""
    raw = [total * s for s in shares]
    out = [int(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)[: total - sum(out)]:
        out[i] += 1
    return out


def make_schedule(total: int, shares: list[float], prep_minutes: int) -> list[dict]:
    """Batches with portions > 0: slot name, ready-by time, start-cooking time."""
    batches = []
    for (name, start, end), portions in zip(config.SLOTS, split_portions(total, shares)):
        if portions == 0:
            continue
        ready = datetime.strptime(start, "%H:%M")
        batches.append({"slot": name, "ready_by": start, "until": end, "portions": portions,
                        "start_cooking": (ready - timedelta(minutes=prep_minutes)).strftime("%H:%M")})
    return batches
