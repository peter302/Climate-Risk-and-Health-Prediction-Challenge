"""LightGBM training with grouped validation. Only out-of-fold predictions are used to pick settings. The test set is not used here."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from config import (
    SEED, N_SPLITS, MAX_TREES, LEARNING_RATE, THRESHOLD_GRID, THRESHOLD_SMOOTH_STEPS,
)

PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": LEARNING_RATE,
    "num_leaves": 63,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.75,
    "bagging_fraction": 0.75,
    "bagging_freq": 1,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
    "seed": SEED,
    "verbosity": -1,
}


def balanced_weights(y):
    """Weights that balance the two classes, like class_weight='balanced'."""
    y = np.asarray(y)
    n = len(y)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    return np.where(y == 1, n / (2 * n_pos), n / (2 * n_neg))


def score(y_true, probs, threshold=0.5):
    preds = (np.asarray(probs) >= threshold).astype(int)
    f1 = f1_score(y_true, preds)
    auc = roc_auc_score(y_true, probs)
    return 0.60 * f1 + 0.40 * auc, f1, auc


def _train(X, y, n_trees, valid=None):
    dtrain = lgb.Dataset(X, label=np.asarray(y), weight=balanced_weights(y))
    kwargs, evals = {}, {}
    if valid is not None:
        Xv, yv = valid
        kwargs = {
            "valid_sets": [lgb.Dataset(Xv, label=np.asarray(yv), reference=dtrain)],
            "valid_names": ["val"],
        }
    booster = lgb.train(PARAMS, dtrain, num_boost_round=n_trees,
                        callbacks=[lgb.record_evaluation(evals)], **kwargs)
    curve = np.array(evals["val"]["auc"]) if valid is not None else None
    return booster, curve


def grouped_cv(X, y, groups):
    """Train each fold on its remaining locations. Return the fold models and the mean AUC for each tree count."""
    folds, curves = [], []
    for tr, va in GroupKFold(n_splits=N_SPLITS).split(X, y, groups):
        booster, curve = _train(X.iloc[tr], y.iloc[tr], MAX_TREES,
                                valid=(X.iloc[va], y.iloc[va]))
        folds.append((va, booster))
        curves.append(curve)
    return folds, np.mean(curves, axis=0)


def choose_n_trees(mean_curve):
    """Tree count with the best mean fold AUC."""
    return int(np.argmax(mean_curve)) + 1


def oof_predictions(folds, X, n_trees):
    oof = np.full(len(X), np.nan)
    for va, booster in folds:
        oof[va] = booster.predict(X.iloc[va], num_iteration=n_trees)
    return oof


def choose_threshold(y, probs):
    """Pick the threshold with the best smoothed score. Returns the threshold, its raw score, and whether it sits at the edge of the grid."""
    raw = np.array([score(y, probs, t)[0] for t in THRESHOLD_GRID])
    smooth = (pd.Series(raw).rolling(THRESHOLD_SMOOTH_STEPS, center=True, min_periods=1)
              .mean().to_numpy())
    best = int(np.argmax(smooth))
    at_edge = best in (0, len(THRESHOLD_GRID) - 1)
    return float(THRESHOLD_GRID[best]), float(raw[best]), at_edge


def train_final(X, y, n_trees):
    booster, _ = _train(X, y, n_trees)
    return booster
