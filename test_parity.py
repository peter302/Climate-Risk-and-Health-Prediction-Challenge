"""Check that the saved artifacts give the same results as training.

Run from the repo root after main.py:
    python test_parity.py --data-dir data --artifacts artifacts --submission submission.csv
"""
import argparse
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

import numpy as np
import pandas as pd

from config import FEATURE_COLUMNS, ID_COL
from data import load_data
from feature_engineering import transform
from predict import ClimateRiskModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(REPO, "data"))
    parser.add_argument("--artifacts", default=os.path.join(REPO, "artifacts"))
    parser.add_argument("--submission", default=os.path.join(REPO, "submission.csv"))
    args = parser.parse_args()

    train, test = load_data(
        os.path.join(args.data_dir, "Train.csv"),
        os.path.join(args.data_dir, "Test.csv"),
        os.path.join(args.data_dir, "climate_features.csv"),
    )
    model = ClimateRiskModel(args.artifacts)

    # state was fitted on training rows only
    assert model.state["lat_edges"][0] == train["latitude"].min()
    assert model.state["lat_edges"][-1] == train["latitude"].max()
    print("ok: latitude bin edges come from training data")

    # every feature is present and the zone features are filled
    feats = transform(test, model.state)
    missing = [c for c in FEATURE_COLUMNS if c not in feats.columns]
    assert not missing, missing
    assert feats[["temp_vs_zone", "precip_zone_mean"]].notna().all().all()
    print(f"ok: all {len(FEATURE_COLUMNS)} feature columns present, zone features populated")

    # one row at a time gives the same answer as the batch
    batch = model.predict(test)
    for i in [0, 17, 500, 1029]:
        one = model.predict(test.iloc[[i]])
        diff = abs(one["TargetRAUC"].iloc[0] - batch["TargetRAUC"].iloc[i])
        assert diff < 1e-9, (i, diff)
    print("ok: single-record predictions match batch predictions")

    # reloaded model gives the same submission
    sub = pd.read_csv(args.submission)
    assert (sub[ID_COL].values == batch[ID_COL].values).all()
    assert (sub["TargetF1"].values == batch["TargetF1"].values).all()
    assert np.allclose(sub["TargetRAUC"].values, batch["TargetRAUC"].values, atol=1e-9)
    print("ok: reloaded model reproduces submission.csv")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
