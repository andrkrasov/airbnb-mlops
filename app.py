import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = Path(os.getenv("MODEL_DIR", "/app/models")) / "model.pkl"
model_store = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Файл модели не найден: {MODEL_PATH}")
    with open(MODEL_PATH, "rb") as f:
        model_store["pipeline"] = pickle.load(f)
    print(f"Модель успешно загружена из {MODEL_PATH}")
    yield
    model_store.clear()


app = FastAPI(title="Airbnb Price Prediction API", lifespan=lifespan)


class ListingFeatures(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: ListingFeatures):
    pipeline = model_store.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    df = pd.DataFrame([features.model_dump()])
    prediction = float(pipeline.predict(df)[0])
    return {"predicted_price": round(prediction, 2)}