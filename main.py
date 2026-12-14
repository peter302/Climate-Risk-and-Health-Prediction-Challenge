"""Train the model and write the submission and artifacts.

Usage (from the repo root):
    python main.py --data-dir data --artifacts artifacts --out submission.csv
"""
import argparse
import json
import os
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn

from config import (
    FEATURE_COLUMNS, EXCLUDE_FEATURES, MAX_TREES, LEARNING_RATE, N_SPLITS, SEED,
    TARGET, GROUP_COL, ID_COL,
)
from data import load_data
from feature_engineering import fit_feature_state, transform
from model import (
    grouped_cv, oof_predictions, choose_n_trees, choose_threshold, train_final, score,
)


def model_columns():
    return [c for c in FEATURE_COLUMNS if c not in EXCLUDE_FEATURES]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--out", default="submission.csv")
    args = parser.parse_args()

    train, test = load_data(
        os.path.join(args.data_dir, "Train.csv"),
        os.path.join(args.data_dir, "Test.csv"),
        os.path.join(args.data_dir, "climate_features.csv"),
    )

    state = fit_feature_state(train)  # learned from training rows only
    cols = model_columns()
    X = transform(train, state)[cols]
    X_test = transform(test, state)[cols]
    y = train[TARGET].reset_index(drop=True)
    groups = train[GROUP_COL].to_numpy()

    print(f"features: {len(cols)}  train rows: {len(X)}  test rows: {len(X_test)}")
    print(f"grouped CV: {N_SPLITS} folds over {len(set(groups))} locations")

    folds, mean_curve = grouped_cv(X, y, groups)
    n_trees = choose_n_trees(mean_curve)
    oof = oof_predictions(folds, X, n_trees)
    threshold, _, at_edge = choose_threshold(y.to_numpy(), oof)
    oof_s, oof_f1, oof_auc = score(y.to_numpy(), oof, threshold)

    print(f"trees chosen: {n_trees}  (mean fold AUC {mean_curve[n_trees - 1]:.4f})")
    print(f"threshold: {threshold:.2f}" + ("  <- at grid edge, check" if at_edge else ""))
    print(f"OOF (grouped): F1={oof_f1:.4f}  AUC={oof_auc:.4f}  score={oof_s:.4f}")

    booster = train_final(X, y, n_trees)
    proba = booster.predict(X_test)
    submission = pd.DataFrame({
        ID_COL: test[ID_COL].to_numpy(),
        "TargetF1": (proba >= threshold).astype(int),
        "TargetRAUC": proba,
    })
    submission.to_csv(args.out, index=False)

    os.makedirs(args.artifacts, exist_ok=True)
    booster.save_model(os.path.join(args.artifacts, "model.txt"))
    with open(os.path.join(args.artifacts, "feature_state.json"), "w") as f:
        json.dump(state, f, indent=2)
    metadata = {
        "feature_columns": cols,
        "exclude_features": EXCLUDE_FEATURES,
        "n_trees": n_trees,
        "threshold": threshold,
        "oof_grouped": {"f1": float(oof_f1), "auc": float(oof_auc), "score": float(oof_s)},
        "cv": {"folds": N_SPLITS, "group_col": GROUP_COL, "n_groups": len(set(groups))},
        "learning_rate": LEARNING_RATE,
        "max_trees_searched": MAX_TREES,
        "seed": SEED,
        "train_rows": len(X),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "versions": {
            "lightgbm": lgb.__version__,
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    with open(os.path.join(args.artifacts, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"saved {args.out} and artifacts in {args.artifacts}/")


if __name__ == "__main__":
    main()
