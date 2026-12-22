"""Project-wide settings. Paths and secrets come from environment variables,
so nothing secret is ever written in the code or committed to git."""
import os
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent

# Where the SQLite database lives. On the server, point this at a persistent disk.
DB_PATH = Path(os.environ.get("DB_PATH", ROOT / "data" / "canteen.db"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
REPORTS_DIR = Path(os.environ.get("REPORTS_DIR", ROOT / "reports"))

# Password for the manager's data-entry pages. Set it on the server.
MANAGER_PASSWORD = os.environ.get("MANAGER_PASSWORD", "")

# All "today / tomorrow" logic uses the canteen's local time.
TZ = ZoneInfo("Asia/Tashkent")

# Tashkent coordinates, used for tomorrow's weather forecast (Open-Meteo: free, no key).
LAT, LON = 41.31, 69.28

# Test split: the same days as in the notebook, from Nov 16 to the end of the
# data on day one. train.py writes it to reports/split.json and it never moves.
TEST_START = "2026-11-16"
SPLIT_FILE = REPORTS_DIR / "split.json"

# Input checks for the data-entry form.
MAX_PORTIONS = 2000   # hard limit: more than this per dish per day is refused
JUMP_FACTOR = 10      # a value 10x the usual needs an extra confirmation

# Public holidays in Uzbekistan (month, day), plus movable Eid dates per year.
# Used only as a default when the manager has not filled the calendar for a day.
FIXED_HOLIDAYS = {(1, 1), (3, 8), (3, 21), (5, 9), (9, 1), (10, 1), (12, 8), (12, 31)}
EXTRA_HOLIDAYS = {"2026-03-20", "2026-05-27", "2027-03-10", "2027-05-17"}

# The features every model sees (same as the notebook), and the target it predicts.
PAST_SALES = ["lag_7", "avg_4_weekdays", "avg_7_days", "avg_28_days", "total_7_days"]
CALENDAR = ["exam", "pre_exam", "break", "resit", "admin_weeks", "break_7d_ago", "days_into_semester"]
WEATHER = ["tavg", "prcp", "wspd"]
NUMERIC_FEATURES = PAST_SALES + CALENDAR + WEATHER + ["price"]
CATEGORICAL_FEATURES = ["dish", "weekday"]
# The model that is released. It ties with SVR on CV MAE, but has less bias and
# fewer large errors (see the notebook, section 9).
FINAL_MODEL = "gradient_boosting"
TARGET = "quantity"

# Cooking schedule: the daily forecast is split into these meal periods using
# each dish's past share of sales per period (canteen/schedule.py).
SLOTS = [("Morning", "09:00", "12:00"), ("Lunch", "12:00", "14:00"),
         ("Afternoon", "14:00", "17:00"), ("Evening", "17:00", "21:00")]
COOK_LEVEL = "forecast"       # "portions to cook": "forecast" = expected sales, "upper" = top of the 80% range
DEFAULT_PREP_MINUTES = 30     # cooking time of a dish until the manager sets its own
PROFILE_PRIOR_ORDERS = 50     # smoothing: dishes with few orders lean on the all-dish pattern
