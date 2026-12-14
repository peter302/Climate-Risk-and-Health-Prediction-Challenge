"""Tests for the prediction API.

These use one synthetic record, so they don't need the data folder.
Run from the repo root with: python -m pytest tests
"""
import pandas as pd
from fastapi.testclient import TestClient

from app import app

RECORD = {
    "ID": "TEST_1",
    "zone": "Rural",
    "gender": "Female",
    "deathdate": "2010-06-15",
    "age": 70.0,
    "avg_temperature": 22.0,
    "max_temperature": 27.0,
    "min_temperature": 18.0,
    "precipitation": 3.0,
    "latitude": 0.6,
    "longitude": 33.5,
    "elevation": 1100.0,
    "hot_days_30d": 5.0,
    "max_daily_rain_30d": 12.0,
    "ndvi_30d": 0.4,
    "ndvi_90d": 0.42,
    "rain_days_30d": 8.0,
    "rain_sum_30d": 90.0,
    "rain_sum_7d": 10.0,
    "rain_sum_90d": 250.0,
    "slope": 3.0,
    "tavg_30d": 22.0,
    "tavg_7d": 22.0,
    "tavg_90d": 21.5,
    "temp_range_mean_30d": 9.0,
    "tmax_30d": 27.0,
    "tmin_30d": 18.0,
}


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["n_trees"] > 0
    assert 0 < body["threshold"] < 1


def test_predict_single_record():
    with TestClient(app) as client:
        response = client.post("/predict", json=RECORD)
    assert response.status_code == 200
    body = response.json()
    assert body["ID"] == RECORD["ID"]
    assert body["TargetF1"] in (0, 1)
    assert 0 <= body["TargetRAUC"] <= 1


def test_predict_batch():
    second = {**RECORD, "ID": "TEST_2", "age": 3.0}
    with TestClient(app) as client:
        response = client.post("/predict/batch", json=[RECORD, second])
    assert response.status_code == 200
    assert [row["ID"] for row in response.json()] == ["TEST_1", "TEST_2"]


def test_predict_batch_empty():
    with TestClient(app) as client:
        response = client.post("/predict/batch", json=[])
    assert response.status_code == 200
    assert response.json() == []


def test_rejects_missing_field():
    incomplete = {key: value for key, value in RECORD.items() if key != "elevation"}
    with TestClient(app) as client:
        response = client.post("/predict", json=incomplete)
    assert response.status_code == 422


def test_predict_csv():
    csv_text = pd.DataFrame([RECORD, {**RECORD, "ID": "TEST_2", "age": 3.0}]).to_csv(index=False)
    with TestClient(app) as client:
        response = client.post(
            "/predict/csv", files={"file": ("records.csv", csv_text, "text/csv")}
        )
    assert response.status_code == 200
    lines = response.text.strip().splitlines()
    assert lines[0] == "ID,TargetF1,TargetRAUC"
    assert len(lines) == 3


def test_predict_csv_missing_column():
    csv_text = pd.DataFrame([RECORD]).drop(columns=["elevation"]).to_csv(index=False)
    with TestClient(app) as client:
        response = client.post(
            "/predict/csv", files={"file": ("records.csv", csv_text, "text/csv")}
        )
    assert response.status_code == 422
    assert "elevation" in response.json()["detail"]
