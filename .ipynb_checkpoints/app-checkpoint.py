import os
import time
import uuid
import numpy as np
import pandas as pd
import joblib
import mlflow.pyfunc

from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager

model = None
model_source = "unknown"
start_time = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, model_source, start_time

    mlflow.set_tracking_uri("http://localhost:5001")
    
    try:
        print("Trying MLflow registry...")
        model = mlflow.pyfunc.load_model("models:/taxi-tip-regressor@champion")
        model_source = "mlflow"
    except Exception:
        print("Falling back to local model...")
        path = os.getenv("MODEL_PATH", "models/best_pipeline.pkl")

        if not os.path.exists(path):
            raise RuntimeError("No model available")

        model = joblib.load(path)
        model_source = "local"

    start_time = time.time()
    yield

app = FastAPI(lifespan=lifespan)

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_source": model_source,
        "uptime": round(time.time() - start_time, 2)
    }

@app.get("/model/info")
def model_info():
    return {
        "model": "taxi-tip-regressor",
        "source": model_source
    }

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])

    # Feature 1: is_weekend (0 or 1)
    # pickup_day_of_week: 5 is Saturday, 6 is Sunday
    df['is_weekend'] = df['pickup_day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    
    # Feature 2: log_trip_distance
    df['log_trip_distance'] = np.log1p(df['trip_distance'])
    
    # Feature 3: trip_duration_minutes (Estimate)
    # If your model requires this, we have to estimate it or provide a default.
    # Usually, for a live prediction where the trip hasn't ended, 
    # we use an average speed estimate (e.g., 2 mins per mile) or just 15.0.
    if 'trip_duration_minutes' not in df.columns:
        df['trip_duration_minutes'] = df['trip_distance'] * 2.0
    
    pred = np.expm1(model.predict(df)[0])

    return {
        "prediction_id": str(uuid.uuid4()),
        "predicted_tip": round(float(pred), 2),
        "features_calculated": {
            "is_weekend": int(df['is_weekend'][0]),
            "log_dist": round(float(df['log_trip_distance'][0]), 2)
    }

@app.post("/predict/batch")
def batch(data: dict):
    df = pd.DataFrame(data["records"])
    preds = np.expm1(model.predict(df))

    return {
        "count": len(preds),
        "predictions": [round(float(p), 2) for p in preds]
    }