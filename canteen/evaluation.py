"""Splits and metrics. Everything is split BY DATE, never at random:
a random split would let the model learn from the future (leakage)."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error


def date_folds(dates: pd.Series, n_splits=5, val_days=14):
    """Expanding-window cross-validation.

    fold 1: train on days before block 1, validate on block 1 (14 open days)
    fold 2: train on days before block 2, validate on block 2
    ...  the training window grows, validation is always in its future.
    Returns a list of (train_row_positions, validation_row_positions).
    """
    days = np.sort(dates.unique())
    folds = []
    for k in range(n_splits, 0, -1):
        start = len(days) - k * val_days
        if start < 28:                       # need at least 4 weeks to learn from
            continue
        block = days[start:start + val_days]
        folds.append((np.where(dates < block[0])[0], np.where(dates.isin(block))[0]))
    return folds


def cross_validate(model, X: pd.DataFrame, y: pd.Series, folds, train_mask=None):
    """Mean and std of MAE over the folds, plus out-of-fold predictions.

    train_mask lets a data fix (e.g. drop typo rows) change what the model
    LEARNS from, while validation is still done on all days, so scores stay comparable."""
    oof = pd.Series(np.nan, index=X.index)
    scores = []
    for tr, va in folds:
        if train_mask is not None:
            tr = tr[train_mask.to_numpy()[tr]]
        fitted = clone(model).fit(X.iloc[tr], y.iloc[tr])
        pred = np.clip(fitted.predict(X.iloc[va]), 0, None)      # no negative portions
        oof.iloc[va] = pred
        scores.append(mean_absolute_error(y.iloc[va], pred))
    return float(np.mean(scores)), float(np.std(scores)), oof


def mae_per_dish(true, pred, food_id) -> dict:
    err = pd.Series(np.abs(np.asarray(true) - np.asarray(pred)), index=food_id.index)
    return {k: round(float(v), 2) for k, v in err.groupby(food_id).mean().items()}


def range_width(true, pred) -> list[float]:
    """80% range, from out-of-fold errors. Busy dishes have larger errors, so the
    error is divided by sqrt(forecast + 0.5) first; the 10th and 90th percentile of
    that number are stored with the model."""
    z = (np.asarray(true) - np.asarray(pred)) / np.sqrt(np.asarray(pred) + 0.5)
    return [round(float(v), 4) for v in np.quantile(z, [0.1, 0.9])]


def add_range(pred: float, z: list[float]) -> tuple[int, int]:
    """(lower, upper) whole portions around one forecast."""
    width = np.sqrt(pred + 0.5)
    return int(np.floor(max(pred + z[0] * width, 0))), int(np.ceil(pred + z[1] * width))
