"""Promotion gate: a candidate (e.g. v2) replaces the live model (e.g. v1) ONLY if
it has a lower MAE on the same held-out days, which neither model trained on.

    python train.py --version v2 --holdout-days 7   # 1. train the candidate
    python promote.py --candidate v2                                 # 2. compare and decide
    python promote.py --rollback v1                                  # undo: make v1 live again

The held-out days are the newest days in the database (the live days the
manager entered after the release). The result is saved to
reports/promotion_<candidate>.json for the monitoring report.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from canteen import config, db, registry
from canteen.features import build_features


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", help="version to test against the live model, e.g. v2")
    ap.add_argument("--rollback", help="make this version live again, e.g. v1")
    args = ap.parse_args()

    if args.rollback:
        registry.set_live(args.rollback, "manual rollback", db.now_str())
        print(f"{args.rollback} is live again. The app picks it up on the next request.")
        return

    live_version = registry.read_registry()["live"]
    live_model, live_meta = registry.load_model(live_version)
    cand_model, cand_meta = registry.load_model(args.candidate)
    days = cand_meta["trained_on"]["holdout_days"]
    if not days:
        sys.exit(f"{args.candidate} was trained without --holdout-days, so no fair comparison is possible.")

    con = db.connect()
    feats = build_features(db.daily_sales(con), db.calendar_df(con))
    start = feats["date"].max() - pd.Timedelta(days=days - 1)
    held = feats[feats["date"] >= start]

    # fairness checks: no model may have seen the held-out days
    if pd.Timestamp(live_meta["trained_on"]["until"]) >= start:
        sys.exit(f"The live model {live_version} trained on data up to {live_meta['trained_on']['until']}, "
                 f"which overlaps the held-out days from {start:%Y-%m-%d}. Wait for more live days.")
    if pd.Timestamp(cand_meta["trained_on"]["until"]) >= start:
        sys.exit("The candidate saw the held-out days; retrain it with --holdout-days.")

    # both models score the SAME rows; new dishes the live model never saw are
    # excluded, because there the app uses the fallback rule, not the model
    held = held[held["food_id"].isin(live_meta["dishes"])]
    y = held[config.TARGET]
    mae_live = mean_absolute_error(y, np.clip(live_model.predict(held), 0, None))
    mae_cand = mean_absolute_error(y, np.clip(cand_model.predict(held), 0, None))
    promote = mae_cand < mae_live

    result = {"time": db.now_str(), "held_out_days": [f"{start:%Y-%m-%d}", f"{feats['date'].max():%Y-%m-%d}"],
              "rows": len(held), live_version: round(mae_live, 2), args.candidate: round(mae_cand, 2),
              "decision": f"promote {args.candidate}" if promote else f"keep {live_version}"}
    (config.REPORTS_DIR / f"promotion_{args.candidate}.json").write_text(json.dumps(result, indent=2))
    print(f"Held-out days {result['held_out_days'][0]} .. {result['held_out_days'][1]} ({len(held)} rows)")
    print(f"  {live_version} (live)      MAE {mae_live:.2f}")
    print(f"  {args.candidate} (candidate) MAE {mae_cand:.2f}")
    if promote:
        registry.set_live(args.candidate, f"MAE {mae_cand:.2f} < {mae_live:.2f} on held-out days", db.now_str())
        print(f"PROMOTED: {args.candidate} is now live.")
    else:
        print(f"NOT promoted: {live_version} stays live. (This is a valid outcome - report it.)")


if __name__ == "__main__":
    main()
