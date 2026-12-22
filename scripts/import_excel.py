"""Load a filled data template (sheets "KFC Data" and "Our Features") into SQLite.

Usage:
    python scripts/import_excel.py path/to/file.xlsx            # add rows
    python scripts/import_excel.py path/to/file.xlsx --replace  # wipe sales+calendar first

Cleaning rules (rows that break them are skipped and saved to
reports/rejected_rows.csv, never loaded silently):
  - date_time must be a date;  food_id must not be empty
  - quantity must be a number between 0 and MAX_PORTIONS
  - discount written as 20 means 20% -> 0.20
  - yes/no columns accept 1/0, TRUE/FALSE, yes/no, ha/yo'q
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from canteen import config, db  # noqa: E402
from canteen.features import to_flag  # noqa: E402

CALENDAR_COLUMNS = ["date", "weekday", "is_holiday", "is_exam_week", "is_class_day",
                    "temperature", "rain"]


def clean_sales(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (good rows, rejected rows with a reason)."""
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if "price" not in df.columns:              # the template has no price column
        df["price"] = None
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    missing = set(db.SALES_COLUMNS) - set(df.columns)
    if missing:
        sys.exit(f"'KFC Data' sheet is missing columns: {sorted(missing)}")
    df = df[db.SALES_COLUMNS].dropna(how="all")

    df["date_time"] = pd.to_datetime(df["date_time"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["discount"] = pd.to_numeric(df["discount"], errors="coerce").fillna(0).astype(float)
    df.loc[df["discount"] > 1, "discount"] /= 100
    df["prepared"] = pd.to_numeric(df["prepared"], errors="coerce")
    df["waste"] = pd.to_numeric(df["waste"], errors="coerce")
    df["sold_out"] = to_flag(df["sold_out"])
    df["store_closed"] = to_flag(df["store_closed"])
    df["food_id"] = df["food_id"].astype(str).str.strip()
    df["food_name"] = df["food_name"].astype(str).str.strip()
    df["order_type"] = df["order_type"].fillna("").astype(str).str.strip().str.lower()

    reason = pd.Series("", index=df.index)
    reason[df["date_time"].isna()] = "bad date_time"
    reason[df["food_id"].isin(["", "nan"])] = "missing food_id"
    reason[df["quantity"].isna()] = "quantity is not a number"
    reason[df["quantity"] < 0] = "negative quantity"
    reason[df["quantity"] > config.MAX_PORTIONS] = f"quantity above {config.MAX_PORTIONS}"

    bad = df[reason != ""].assign(reason=reason[reason != ""])
    good = df[reason == ""].copy()
    good["date_time"] = good["date_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    good["quantity"] = good["quantity"].astype(int)
    return good, bad


def clean_calendar_rows(raw: pd.DataFrame) -> list[dict]:
    cal = raw.copy()
    cal.columns = [str(c).strip() for c in cal.columns]
    missing = set(CALENDAR_COLUMNS) - set(cal.columns)
    if missing:
        sys.exit(f"'Our Features' sheet is missing columns: {sorted(missing)}")
    cal = cal.dropna(subset=["date"])
    cal["date"] = pd.to_datetime(cal["date"]).dt.strftime("%Y-%m-%d")
    for c in ["is_holiday", "is_exam_week", "is_class_day"]:
        cal[c] = to_flag(cal[c])
    for c in ["temperature", "rain"]:
        cal[c] = pd.to_numeric(cal[c], errors="coerce")
    cal = cal[CALENDAR_COLUMNS].astype(object).where(cal[CALENDAR_COLUMNS].notna(), None)
    return cal.to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xlsx", type=Path)
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args()

    xl = pd.ExcelFile(args.xlsx)
    sales, bad = clean_sales(pd.read_excel(xl, "KFC Data"))
    calendar = clean_calendar_rows(pd.read_excel(xl, "Our Features"))

    con = db.connect()
    if args.replace:
        con.execute("DELETE FROM sales")
        con.execute("DELETE FROM calendar")
    db.insert_sales(con, sales, source=f"excel:{args.xlsx.name}")
    for row in calendar:
        db.upsert_calendar(con, row)
    print(f"Loaded {len(sales)} sales rows and {len(calendar)} calendar days into {config.DB_PATH}")
    if len(bad):
        config.REPORTS_DIR.mkdir(exist_ok=True)
        bad.to_csv(config.REPORTS_DIR / "rejected_rows.csv", index=False)
        print(f"Rejected {len(bad)} rows -> reports/rejected_rows.csv")


if __name__ == "__main__":
    main()
