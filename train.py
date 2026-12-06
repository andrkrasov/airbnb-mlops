import os
import pickle
from pathlib import Path

import boto3
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def main():
    bucket = os.environ["S3_BUCKET"]
    key = os.environ["S3_KEY"]
    endpoint_url = os.environ["S3_ENDPOINT_URL"]
    key_id = os.environ["KEY_ID"]
    access_key = os.environ["ACCESS_KEY"]
    region_name = os.getenv("S3_REGION", "ru-central1")
    model_dir = Path(os.getenv("MODEL_DIR", "/app/models"))

    print(f"Читаем данные из s3://{bucket}/{key}...")
    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=key_id,
        aws_secret_access_key=access_key,
        region_name=region_name,
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    df = pd.read_csv(response["Body"])

    target = "price"
    df_clean = df.dropna(subset=[target]).copy()

    X = df_clean.drop(columns=["listing_id", "snapshot_date", target])
    y = df_clean[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    num_cols = [
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights",
    ]
    cat_cols = [
        "neighbourhood_cleansed",
        "property_type",
        "room_type",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        ]
    )

    print("Обучаем Pipeline...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = root_mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"Метрики на тесте -> MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.4f}")

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)

    print(f"Модель успешно сохранена в {model_path}")


if __name__ == "__main__":
    main()