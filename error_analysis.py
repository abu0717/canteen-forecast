"""Error-analysis worksheet: the 20 worst predictions on VALIDATION data
(out-of-fold CV predictions on the training part - never the test set).

    python error_analysis.py [--model decision_tree] [--drop-outliers]

Writes reports/error_worksheet.csv with the template columns
(Example ID, True value, Predicted, Error, Cause, Note). "Cause" is pre-filled
with a SUGGESTION from simple rules; check each row by hand and correct it.
Cause categories (handbook): wrong label, missing feature, rare case,
typo or outlier, duplicate or leakage, other.
"""
import argparse
import json

import pandas as pd

from canteen import config, db
from canteen.evaluation import cross_validate, date_folds
from canteen.features import build_features
from canteen.models import CANDIDATES, make_model
from train import learn_mask


def suggest_cause(r) -> tuple[str, str]:
    median = r["dish_median"]
    if r["quantity"] > 4 * max(median, 5):
        return "typo or outlier", f"{int(r['quantity'])} sold vs usual ~{int(median)}"
    if r["sold_out"] == 1 and r["pred"] > r["quantity"]:
        return "wrong label", "sold out: label is what was cooked, true demand was higher"
    if r["lag_7"] > 4 * max(median, 5) or r["avg_7_days"] > 3 * max(median, 5):
        return "typo or outlier", "a typo last week pulled the forecast up"
    if r["is_holiday"] == 1:
        return "missing feature", "public holiday: not a model feature"
    if r["break"] != r["break_7d_ago"]:
        return "rare case", "first week of a semester or break"
    if r["quantity"] == 0 and r["pred"] > 5:
        return "wrong label", "usually sells, 0 sold: probably sold out or not cooked"
    return "other", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.FINAL_MODEL)
    ap.add_argument("--drop-outliers", action="store_true")
    ap.add_argument("--drop-sold-out", action="store_true")
    ap.add_argument("--out", default="error_worksheet.csv")
    args = ap.parse_args()
    params = dict(CANDIDATES)[args.model]

    con = db.connect()
    feats = build_features(db.daily_sales(con), db.calendar_df(con))
    split = json.loads(config.SPLIT_FILE.read_text())
    train = feats[feats["date"] < pd.Timestamp(split["test_start"])].reset_index(drop=True)
    keep = learn_mask(train, args.drop_outliers, args.drop_sold_out)
    mae, _, oof = cross_validate(make_model(args.model, **params), train, train[config.TARGET],
                                 date_folds(train["date"]), train_mask=keep)

    df = train.assign(pred=oof).dropna(subset=["pred"])
    df["dish_median"] = df.groupby("food_id")["quantity"].transform("median")
    df["error"] = df["pred"] - df["quantity"]
    worst = df.reindex(df["error"].abs().sort_values(ascending=False).index).head(20)
    causes = worst.apply(suggest_cause, axis=1, result_type="expand")
    sheet = pd.DataFrame({
        "Example ID": worst["date"].dt.strftime("%Y-%m-%d") + " " + worst["dish"],
        "True value": worst["quantity"].astype(int),
        "Predicted": worst["pred"].round(1),
        "Error": worst["error"].round(1),
        "Cause": causes[0], "Note": causes[1],
    })
    out = config.REPORTS_DIR / args.out
    sheet.to_csv(out, index=False)
    print(f"Model {args.model} {params}, CV MAE {mae:.2f}. 20 worst -> {out}\n")
    print(sheet.to_string(index=False))
    print("\nCount per cause:\n" + sheet["Cause"].value_counts().to_string())


if __name__ == "__main__":
    main()
