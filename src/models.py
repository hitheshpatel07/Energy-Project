# src/models.py
"""
Model training & evaluation utilities for the Energy Analytics project.

Provides:
 - train_gbdt_with_imputer: Pipeline with SimpleImputer -> StandardScaler -> GradientBoostingRegressor
 - train_histgbdt: HistGradientBoostingRegressor which accepts NaNs natively
 - evaluate_timeseries_model_with_pipeline: TimeSeriesSplit evaluation that clones estimator per fold
 - Compatibility aliases for older import names (train_gbdt, evaluate_timeseries_model)
"""

from typing import List, Any, Optional
import joblib

import pandas as pd
import numpy as np

from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.base import clone

# ---------------------------
# Training functions
# ---------------------------

def train_gbdt_with_imputer(
    X: pd.DataFrame,
    y: pd.Series,
    save_path: Optional[str] = None,
    random_state: int = 0,
    impute_strategy: str = "median",
    n_estimators: int = 200
) -> Pipeline:
    """
    Train a pipeline that handles missing values via imputation and fits a GradientBoostingRegressor.

    Pipeline: SimpleImputer(strategy=impute_strategy) -> StandardScaler -> GradientBoostingRegressor

    Args:
        X: feature DataFrame (may contain NaNs)
        y: target Series
        save_path: optional path to joblib.dump the fitted pipeline
        random_state: random seed for the regressor
        impute_strategy: 'median' (default) or 'mean'
        n_estimators: number of trees for GBDT

    Returns:
        fitted sklearn Pipeline
    """
    imputer = SimpleImputer(strategy=impute_strategy)
    scaler = StandardScaler()
    gbdt = GradientBoostingRegressor(n_estimators=n_estimators, random_state=random_state)

    pipe = Pipeline([
        ("imputer", imputer),
        ("scaler", scaler),
        ("model", gbdt)
    ])

    pipe.fit(X, y)

    if save_path:
        joblib.dump(pipe, save_path)

    return pipe


def train_histgbdt(
    X: pd.DataFrame,
    y: pd.Series,
    save_path: Optional[str] = None,
    random_state: int = 0,
    max_iter: int = 100
) -> HistGradientBoostingRegressor:
    """
    Train HistGradientBoostingRegressor which supports missing values (NaNs) natively.

    Args:
        X: feature DataFrame (may contain NaNs)
        y: target Series
        save_path: optional path to joblib.dump the fitted model
        random_state: random seed
        max_iter: maximum iterations for the HistGradientBoostingRegressor

    Returns:
        fitted HistGradientBoostingRegressor
    """
    model = HistGradientBoostingRegressor(max_iter=max_iter, random_state=random_state)
    model.fit(X, y)

    if save_path:
        joblib.dump(model, save_path)

    return model


# ---------------------------
# Evaluation utilities
# ---------------------------

def evaluate_timeseries_model_with_pipeline(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 3,
) -> List[float]:
    """
    Evaluate an estimator or pipeline using TimeSeriesSplit and return MAE for each fold.

    The estimator will be cloned per fold (using sklearn.clone) to avoid data leakage between folds.

    Args:
        estimator: sklearn estimator or Pipeline (must implement fit/predict)
        X: features (DataFrame)
        y: target (Series)
        n_splits: number of time-series splits

    Returns:
        List of MAE values, one per test fold
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    maes: List[float] = []

    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

        try:
            est = clone(estimator)
        except Exception:
            # If clone fails, instantiate a new estimator by training from scratch (best-effort)
            est = estimator

        est.fit(X_tr, y_tr)
        preds = est.predict(X_te)
        maes.append(float(mean_absolute_error(y_te, preds)))

    return maes


# ---------------------------
# Compatibility aliases
# ---------------------------
# Keep old import names working (some pages may import train_gbdt / evaluate_timeseries_model)
try:
    train_gbdt = train_gbdt_with_imputer  # backward-compatible alias
except NameError:
    pass

try:
    evaluate_timeseries_model = evaluate_timeseries_model_with_pipeline  # alias
except NameError:
    pass
