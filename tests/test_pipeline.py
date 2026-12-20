import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pickle
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import app as api_app

NUM = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
CAT = ["neighbourhood_cleansed", "property_type", "room_type"]
COLS = ["listing_id", "snapshot_date"] + NUM + CAT + ["price"]

@pytest.fixture
def sample_df():
    rows = [
        [1, "2025-01-01", 51.51, -0.17, 4, 1.0, 2.0, 2.0, 2.0, "Westminster", "Entire rental unit", "Entire home/apt", 200.0],
        [2, "2025-01-01", 51.52, -0.12, 2, None, 1.0, 1.0, 1.0, "Camden", "Private room in home", "Private room", 95.0],
        [3, "2025-01-01", 51.50, -0.08, 6, 2.0, 3.0, None, 3.0, "Tower Hamlets", "Entire condo", "Entire home/apt", 310.0],
        [4, "2025-01-01", 51.49, -0.19, 1, 1.0, 1.0, 1.0, 1.0, "Chelsea", "Entire rental unit", "Entire home/apt", None],
    ]
    return pd.DataFrame(rows, columns=COLS)

@pytest.fixture
def fitted_pipeline(sample_df):
    clean = sample_df.dropna(subset=["price"])
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    pipe = Pipeline([("preprocessor", prep), ("model", RandomForestRegressor(n_estimators=10, random_state=42))])
    return pipe.fit(clean[NUM + CAT], clean["price"]), clean[NUM + CAT]

def test_data_preparation(sample_df):
    clean = sample_df.dropna(subset=["price"])
    X = clean.drop(columns=["listing_id", "snapshot_date", "price"])
    assert len(clean) == 3 and list(X.columns) == NUM + CAT

def test_pipeline_predict(fitted_pipeline):
    pipe, X = fitted_pipeline
    X_new = X.iloc[:2].copy()
    X_new.loc[0, "neighbourhood_cleansed"] = "Unknown"
    preds = pipe.predict(X_new)
    assert len(preds) == 2 and all(p > 0 for p in preds)

def test_save_and_load(fitted_pipeline, tmp_path):
    pipe, X = fitted_pipeline
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(pipe, f)
    with open(path, "rb") as f:
        loaded = pickle.load(f)
    assert list(pipe.predict(X)) == pytest.approx(list(loaded.predict(X)))

def test_api_predict(fitted_pipeline, tmp_path, monkeypatch):
    pipe, X = fitted_pipeline
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(pipe, f)
    monkeypatch.setattr(api_app, "MODEL_PATH", path)
    payload = X.iloc[0].to_dict()
    with TestClient(api_app.app) as client:
        res = client.post("/predict", json=payload)
    assert res.status_code == 200 and res.json()["predicted_price"] > 0