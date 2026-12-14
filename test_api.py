import json
import urllib.error
import urllib.request

import pandas as pd


test = pd.read_csv("data/Test.csv")
features = pd.read_csv("data/climate_features.csv")


merged = test.merge(features, on="ID", how="left", suffixes=("", "_feat"))


row = json.loads(merged.iloc[[0]].to_json(orient="records"))[0]


body = json.dumps(row).encode("utf-8")
request = urllib.request.Request(
    "http://127.0.0.1:8000/predict",
    data=body,
    headers={"Content-Type": "application/json"},
)


try:
    with urllib.request.urlopen(request) as response:
        print(response.read().decode("utf-8"))
except urllib.error.HTTPError as error:
    print("Status:", error.code)
    print(error.read().decode("utf-8"))