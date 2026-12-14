r"""Climate risk model API."""
import json
import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ValidationError

from predict import ClimateRiskModel

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


class ClimateRecord(BaseModel):
    ID: str
    zone: str
    gender: str
    deathdate: str
    age: float
    avg_temperature: float
    max_temperature: float
    min_temperature: float
    precipitation: float
    latitude: float
    longitude: float
    elevation: float
    hot_days_30d: float
    max_daily_rain_30d: float
    ndvi_30d: float
    ndvi_90d: float
    rain_days_30d: float
    rain_sum_30d: float
    rain_sum_7d: float
    rain_sum_90d: float
    slope: float
    tavg_30d: float
    tavg_7d: float
    tavg_90d: float
    temp_range_mean_30d: float
    tmax_30d: float
    tmin_30d: float


class PredictionResponse(BaseModel):
    ID: str
    TargetF1: int
    TargetRAUC: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load once at startup, not on every request
    app.state.model = ClimateRiskModel(ARTIFACT_DIR)
    with open(os.path.join(ARTIFACT_DIR, "metadata.json"), encoding="utf-8") as f:
        app.state.metadata = json.load(f)
    yield


app = FastAPI(title="Climate risk model", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    metadata = request.app.state.metadata
    return {
        "status": "ok",
        "n_trees": metadata["n_trees"],
        "threshold": metadata["threshold"],
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(record: ClimateRecord, request: Request):
    frame = pd.DataFrame([record.model_dump()])
    result = request.app.state.model.predict(frame).iloc[0]
    return PredictionResponse(
        ID=str(result["ID"]),
        TargetF1=int(result["TargetF1"]),
        TargetRAUC=float(result["TargetRAUC"]),
    )


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(records: list[ClimateRecord], request: Request):
    if not records:
        return []
    frame = pd.DataFrame([record.model_dump() for record in records])
    results = request.app.state.model.predict(frame)
    return [
        PredictionResponse(
            ID=str(row.ID),
            TargetF1=int(row.TargetF1),
            TargetRAUC=float(row.TargetRAUC),
        )
        for row in results.itertuples()
    ]


@app.post("/predict/csv")
def predict_csv(file: UploadFile, request: Request):
    frame = pd.read_csv(file.file)
    if frame.empty:
        raise HTTPException(status_code=400, detail="The file has no rows.")

    missing = [name for name in ClimateRecord.model_fields if name not in frame.columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing columns: {missing}")

    rows = frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")
    try:
        records = [ClimateRecord(**row) for row in rows]
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=error.errors()[:20])

    frame_in = pd.DataFrame([record.model_dump() for record in records])
    results = request.app.state.model.predict(frame_in)
    return Response(
        content=results.to_csv(index=False),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=predictions.csv"},
    )