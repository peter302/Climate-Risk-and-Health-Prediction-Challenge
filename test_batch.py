import json
import urllib.request

import pandas as pd


test = pd.read_csv("data/Test.csv")
features = pd.read_csv("data/climate_features.csv")
merged = test.merge(features, on="ID", how="left", suffixes=("", "_feat"))


rows = json.loads(merged.iloc[:3].to_json(orient="records"))


body = json.dumps(rows).encode("utf-8")
request = urllib.request.Request(
    "http://127.0.0.1:8000/predict/batch",
    data=body,
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request) as response:
    print(response.read().decode("utf-8"))