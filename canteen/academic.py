"""Academic calendar of the university, the same dates as in the notebook.
Add the new dates here every semester."""
from datetime import timedelta

import pandas as pd


def _days(*ranges) -> set:
    return {d for start, end in ranges for d in pd.date_range(start, end)}


SEMESTER_START = [pd.Timestamp("2026-02-01"), pd.Timestamp("2026-09-09")]
BREAK = _days(("2026-05-24", "2026-09-08"), ("2026-12-26", "2027-01-31"))
EXAM_RANGES = [("2026-03-15", "2026-03-26"), ("2026-05-10", "2026-05-21"),
               ("2026-10-19", "2026-10-30"), ("2026-12-14", "2026-12-25")]
EXAM = _days(*EXAM_RANGES)
PRE_EXAM = {pd.Timestamp(s) - timedelta(days=k) for s, _ in EXAM_RANGES for k in range(1, 8)}
RESIT = _days(("2026-06-07", "2026-06-11"), ("2027-01-11", "2027-01-15"))
ADMIN = _days(("2026-06-21", "2026-08-24"))        # only administration on campus


def days_into_semester(day: pd.Timestamp) -> int:
    """Days since the semester started; 0 during a break."""
    if day in BREAK:
        return 0
    return (day - max(s for s in SEMESTER_START if s <= day)).days
