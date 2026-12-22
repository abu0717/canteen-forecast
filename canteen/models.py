"""Baselines and models, the same ones as in the notebook. Every candidate is ONE
scikit-learn Pipeline (preprocessing + estimator), so train.py and the app treat
them all the same."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

SEED = 42


class PerDishMedian(BaseEstimator, RegressorMixin):
    """Dummy baseline from the brief: DummyRegressor(median), one per dish."""

    def fit(self, X, y):
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        self.medians_ = y.groupby(X["dish"]).median().to_dict()
        self.global_median_ = float(y.median())
        return self

    def predict(self, X):
        return (
            X["dish"]
            .map(self.medians_)
            .fillna(self.global_median_)
            .to_numpy(dtype=float)
        )


class SameWeekdayLastWeek(BaseEstimator, RegressorMixin):
    """Smart baseline from the brief: tomorrow = same weekday last week (lag_7)."""

    def fit(self, X, y):
        self.fitted_ = True
        return self

    def predict(self, X):
        return X["lag_7"].to_numpy(dtype=float)


def preprocessor() -> ColumnTransformer:
    """Numbers: scaled (needed for kNN and SVR). The imputer only matters in the
    app, when tomorrow's weather cannot be loaded: it fills in the training median.
    Categories: one-hot; a dish never seen in training becomes all zeros, not a crash."""
    numbers = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numbers, NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


ESTIMATORS = {
    "linear_regression": lambda: LinearRegression(),
    "knn": lambda: KNeighborsRegressor(),
    "decision_tree": lambda: DecisionTreeRegressor(random_state=SEED),
    "svr": lambda: SVR(),
    "random_forest": lambda: RandomForestRegressor(
        n_estimators=300, random_state=SEED, n_jobs=-1
    ),
    "gradient_boosting": lambda: GradientBoostingRegressor(
        subsample=0.7, max_features=0.5, random_state=SEED
    ),
}


def make_model(name: str, **params) -> Pipeline:
    if name == "dummy_median":
        return Pipeline([("model", PerDishMedian())])
    if name == "same_weekday_last_week":
        return Pipeline([("model", SameWeekdayLastWeek())])
    if name not in ESTIMATORS:
        raise ValueError(f"unknown model {name!r}")
    return Pipeline(
        [("prep", preprocessor()), ("model", ESTIMATORS[name]().set_params(**params))]
    )


# Candidates compared in train.py, with the settings found by the grid search in the notebook.
CANDIDATES = [
    ("dummy_median", {}),
    ("same_weekday_last_week", {}),
    ("linear_regression", {}),
    ("knn", {"n_neighbors": 40, "weights": "distance"}),
    ("decision_tree", {"max_depth": 6, "min_samples_leaf": 20}),
    ("svr", {"C": 10, "epsilon": 0.1, "gamma": 0.003}),
    ("random_forest", {"max_features": 0.2, "min_samples_leaf": 3}),
    ("gradient_boosting", {"learning_rate": 0.02, "max_depth": 4, "n_estimators": 300}),
]
