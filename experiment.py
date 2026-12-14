"""Compare feature sets with the same grouped CV as main.py.

Run with: python experiment.py
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

from config import FEATURE_COLUMNS, TARGET, GROUP_COL
from data import load_data
from feature_engineering import fit_feature_state, transform
from model import grouped_cv, oof_predictions, choose_n_trees, choose_threshold, score

data_dir = os.path.join(REPO, "data")
train, test = load_data(
    os.path.join(data_dir, "Train.csv"),
    os.path.join(data_dir, "Test.csv"),
    os.path.join(data_dir, "climate_features.csv"),
)
state = fit_feature_state(train)
X_all = transform(train, state)
y = train[TARGET].reset_index(drop=True)
groups = train[GROUP_COL].to_numpy()

print(f"year range  train: {X_all['year'].min():.0f}-{X_all['year'].max():.0f}"
      f"   test: {transform(test, state)['year'].min():.0f}-{transform(test, state)['year'].max():.0f}")

variants = {
    "all features": FEATURE_COLUMNS,
    "without year": [c for c in FEATURE_COLUMNS if c != "year"],
}
for name, cols in variants.items():
    folds, curve = grouped_cv(X_all[cols], y, groups)
    n = choose_n_trees(curve)
    oof = oof_predictions(folds, X_all[cols], n)
    t, _, edge = choose_threshold(y.to_numpy(), oof)
    s_tuned, f1, auc = score(y.to_numpy(), oof, t)
    s_05 = score(y.to_numpy(), oof, 0.5)[0]
    checkpoints = {k: curve[k - 1] for k in (100, 200, 300, 400, 600)}
    print(f"\n{name}  ({len(cols)} features)")
    print(f"  mean fold AUC by tree count: " + "  ".join(f"{k}:{v:.4f}" for k, v in checkpoints.items()))
    print(f"  chosen trees={n}  OOF AUC={auc:.4f}  score@0.5={s_05:.4f}")
    print(f"  tuned threshold={t:.2f}{' (grid edge)' if edge else ''}  F1={f1:.4f}  score={s_tuned:.4f}")
