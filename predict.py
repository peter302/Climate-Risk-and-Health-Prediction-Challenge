"""Load the saved model and score records."""
import json
import os

import lightgbm as lgb
import pandas as pd

from feature_engineering import transform

ID_COL = "ID"


class ClimateRiskModel:
    def __init__(self, artifact_dir):
        with open(os.path.join(artifact_dir, "metadata.json")) as f:
            self.meta = json.load(f)
        with open(os.path.join(artifact_dir, "feature_state.json")) as f:
            self.state = json.load(f)
        self.booster = lgb.Booster(model_file=os.path.join(artifact_dir, "model.txt"))
        self.threshold = self.meta["threshold"]

    def predict(self, records):
        X = transform(records, self.state)[self.meta["feature_columns"]]
        proba = self.booster.predict(X)
        return pd.DataFrame({
            ID_COL: records[ID_COL].to_numpy(),
            "TargetF1": (proba >= self.threshold).astype(int),
            "TargetRAUC": proba,
        })
