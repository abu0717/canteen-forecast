"""Rebuild the model from the database in one command.

    python train.py --version exp --note "why"            # experiment: CV only, saves nothing
    python train.py --version v1 --evaluate-test          # release v1 (scores the test set)
    python train.py --version v2 --holdout-days 7         # v2 candidate, judged by promote.py

Steps
1. Read sales + calendar from SQLite and build features (canteen/features.py).
2. Split by date. The test set starts at config.TEST_START (same as the notebook);
   it is frozen in reports/split.json on the first run and never moves.
3. Compare baselines and models with cross-validation on the training
   part only. Every run is appended to reports/experiment_log.csv (never deleted).
4. Save the final model (config.FINAL_MODEL, or --model) as models/model_<version>.joblib + .json.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from canteen import config, db, registry
from canteen.evaluation import cross_validate, date_folds, mae_per_dish, range_width
from canteen.features import build_features
from canteen.models import CANDIDATES, make_model

LOG = config.REPORTS_DIR / "experiment_log.csv"


def frozen_split(feats: pd.DataFrame) -> dict:
    """Create the test split on the first run, then always reuse it."""
    if config.SPLIT_FILE.exists():
        return json.loads(config.SPLIT_FILE.read_text())
    last = feats["date"].max()
    split = {"test_start": config.TEST_START,
             "test_end": last.strftime("%Y-%m-%d"),
             "created": db.now_str(), "test_evaluations": []}
    config.REPORTS_DIR.mkdir(exist_ok=True)
    config.SPLIT_FILE.write_text(json.dumps(split, indent=2))
    print(f"Test split frozen: {split['test_start']} .. {split['test_end']}.")
    return split


def learn_mask(df: pd.DataFrame, drop_outliers: bool, drop_sold_out: bool) -> pd.Series:
    """Which rows the model may LEARN from (data fixes). Evaluation always uses all rows."""
    keep = pd.Series(True, index=df.index)
    if drop_outliers:   # typo-like rows: more than 4x the dish's usual day
        median = df.groupby("food_id")["quantity"].transform("median").clip(lower=5)
        keep &= df["quantity"] <= 4 * median
    if drop_sold_out:   # sold-out days show what was cooked, not what students wanted
        keep &= df["sold_out"] == 0
    return keep


def append_log(rows: list[dict]) -> int:
    config.REPORTS_DIR.mkdir(exist_ok=True)
    old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
    run = int(old["run"].max()) + 1 if len(old) else 1
    pd.concat([old, pd.DataFrame(rows).assign(run=run)], ignore_index=True).to_csv(LOG, index=False)
    return run


def score_test(results, train, keep, test) -> dict:
    """Score the best setting of each model family on the test set. Called once, at v1."""
    best_per_family = {}
    for r in sorted(results, key=lambda r: r["cv_mae"]):
        best_per_family.setdefault(r["model"], r)
    report = {}
    for family, r in best_per_family.items():
        model = make_model(r["model"], **r["params"]).fit(train[keep], train.loc[keep, config.TARGET])
        pred = np.clip(model.predict(test), 0, None)
        ok = (test["sold_out"] == 0).to_numpy()
        report[family] = {
            "params": r["params"], "cv_mae": round(r["cv_mae"], 2),
            "test_mae": round(mean_absolute_error(test[config.TARGET], pred), 2),
            "test_bias": round(float(np.mean(pred - test[config.TARGET])), 2),
            "test_mae_not_sold_out_days": round(mean_absolute_error(test[config.TARGET][ok], pred[ok]), 2),
            "test_mae_per_dish": mae_per_dish(test[config.TARGET], pred, test["food_id"]),
        }
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True, help="v1, v2, ... to save a model; 'exp' = CV only")
    ap.add_argument("--evaluate-test", action="store_true", help="score the frozen test set (v1 release only)")
    ap.add_argument("--holdout-days", type=int, default=0, help="v2: keep the last N days for promote.py")
    ap.add_argument("--drop-outliers", action="store_true", help="data fix: do not learn from typo-like rows")
    ap.add_argument("--drop-sold-out", action="store_true", help="data fix: do not learn from sold-out days")
    ap.add_argument("--model", default=config.FINAL_MODEL, choices=sorted({name for name, _ in CANDIDATES}),
                    help="which model to save (default: the final model from the notebook)")
    ap.add_argument("--note", default="", help="why you tried this (goes into the experiment log)")
    args = ap.parse_args()

    # ---- 1. data
    con = db.connect()
    daily = db.daily_sales(con)
    if daily.empty:
        sys.exit("No sales in the database. Run scripts/import_jowi.py first.")
    feats = build_features(daily, db.calendar_df(con))
    split = frozen_split(feats)
    if args.evaluate_test and split["test_evaluations"]:
        sys.exit(f"The test set was already used: {split['test_evaluations']}. "
                 "It is scored once, at the v1 release. Use CV for later choices.")

    # ---- 2. which days may this run learn from?
    if args.holdout_days:          # v2: everything except the newest N days
        if args.evaluate_test:
            sys.exit("--evaluate-test is only for v1. v2 is judged by promote.py.")
        cut = feats["date"].max() - pd.Timedelta(days=args.holdout_days - 1)
        train, test = feats[feats["date"] < cut], None
    else:                          # v1 / experiments: everything before the frozen test split
        cut = pd.Timestamp(split["test_start"])
        train, test = feats[feats["date"] < cut], feats[feats["date"] >= cut]
    train = train.reset_index(drop=True)
    keep = learn_mask(train, args.drop_outliers, args.drop_sold_out)
    changes = [n for n, on in [("drop typo rows", args.drop_outliers),
                               ("drop sold-out days", args.drop_sold_out)] if on]
    folds = date_folds(train["date"])
    print(f"Training part: {len(train)} rows, {train['date'].min():%Y-%m-%d} .. "
          f"{train['date'].max():%Y-%m-%d}, {len(folds)} CV folds, learning from {int(keep.sum())} rows")

    # ---- 3. compare all candidates with CV (training part only)
    results = []
    for name, params in CANDIDATES:
        mae, std, oof = cross_validate(make_model(name, **params), train, train[config.TARGET],
                                       folds, train_mask=keep)
        results.append({"model": name, "params": params, "cv_mae": mae, "cv_std": std, "oof": oof})
        print(f"  {name:24s} CV MAE {mae:6.3f} ± {std:.2f}")
    lowest = min(results, key=lambda r: r["cv_mae"])
    best = next(r for r in results if r["model"] == args.model)
    print(f"Lowest CV MAE: {lowest['model']} {lowest['cv_mae']:.3f} | to save: {best['model']} {best['cv_mae']:.3f}")

    run = append_log([{
        "run": None, "date": db.now_local().strftime("%Y-%m-%d"), "version": args.version,
        "model": r["model"], "params": json.dumps(r["params"]),
        "what_changed": ", ".join(changes) or "all rows", "why": args.note,
        "cv_mae": round(r["cv_mae"], 3), "cv_std": round(r["cv_std"], 3),
        "kept": "yes" if r is best else "no"} for r in results])
    print(f"Logged as run {run} in {LOG}")
    if args.version == "exp":
        return

    # ---- 4. test set, once
    test_report = None
    if args.evaluate_test:
        test_report = score_test(results, train, keep, test)
        print(f"TEST MAE: chosen {test_report[best['model']]['test_mae']} portions, "
              f"smart baseline {test_report['same_weekday_last_week']['test_mae']}")
        split["test_evaluations"].append({"version": args.version, "time": db.now_str()})
        config.SPLIT_FILE.write_text(json.dumps(split, indent=2))

    # ---- 5. final fit on every day this version may use, then save
    # v1: refit on train + test (the test score is already recorded).
    # v2: refit on everything except the held-out days.
    final_rows = (feats if not args.holdout_days else train).reset_index(drop=True)
    final_keep = learn_mask(final_rows, args.drop_outliers, args.drop_sold_out)
    model = make_model(best["model"], **best["params"]).fit(final_rows[final_keep],
                                                           final_rows.loc[final_keep, config.TARGET])
    has_oof = best["oof"].notna()
    meta = {
        "version": args.version, "trained_at": db.now_str(),
        "model": best["model"], "params": best["params"], "data_fixes": changes,
        "numeric_features": config.NUMERIC_FEATURES,
        "metric": "MAE in portions per dish per day",
        "cv_mae": round(best["cv_mae"], 2), "cv_std": round(best["cv_std"], 2),
        "cv_mae_per_dish": mae_per_dish(train[config.TARGET][has_oof], best["oof"][has_oof],
                                        train["food_id"][has_oof]),
        "cv_all_candidates": [{"model": r["model"], "params": r["params"], "cv_mae": round(r["cv_mae"], 2)}
                              for r in results],
        "test": test_report, "test_period": [split["test_start"], split["test_end"]],
        "trained_on": {"from": f"{final_rows['date'].min():%Y-%m-%d}",
                       "until": f"{final_rows['date'].max():%Y-%m-%d}",
                       "rows": int(final_keep.sum()), "holdout_days": args.holdout_days},
        "dishes": sorted(final_rows["food_id"].unique()),
        "feature_ranges": {c: [float(final_rows[c].min()), float(final_rows[c].max())]
                           for c in ["tavg", "prcp", "wspd", "quantity"]},
        "range_80": range_width(train[config.TARGET][has_oof], best["oof"][has_oof]),
        "experiment_run": run,
    }
    registry.save_model(args.version, model, meta)
    print(f"Saved models/model_{args.version}.joblib and models/model_{args.version}.json")
    if registry.read_registry()["live"] is None:
        registry.set_live(args.version, "first release", db.now_str())
        print(f"{args.version} is now the live model")


if __name__ == "__main__":
    main()
