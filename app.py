import os
import time
import uuid
import numpy as np
import pandas as pd
import joblib
import mlflow.pyfunc

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse 
from contextlib import asynccontextmanager
from pydantic import BaseModel, Field, validator
from typing import List

model = None
model_source = "unknown"
start_time = None
# Defined as globals so they are accessible by /model/info
MODEL_METRICS = {"mae": 1.99, "rmse": 2.87, "r2": 0.26} # Use your actual metrics
MODEL_FEATURES = [
    "trip_distance", "fare_amount", "passenger_count", 
    "pickup_hour", "pickup_day_of_week", "is_weekend", 
    "trip_duration_minutes", "log_trip_distance"
]

# TASK 2.1: Pydantic Validation (Must have at least 5 fields with constraints)
class TaxiTrip(BaseModel):
    passenger_count: float = Field(..., ge=1, description="Must have at least 1 passenger")
    trip_distance: float = Field(..., gt=0, description="Distance must be positive")
    fare_amount: float = Field(..., gt=0)
    pickup_hour: int = Field(..., ge=0, le=23)
    pickup_day_of_week: int = Field(..., ge=0, le=6)
    
class BatchRequest(BaseModel):
    # TASK 2.2: Enforce max 100 records
    records: List[TaxiTrip] = Field(..., max_length=100)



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

# TASK 2.2: Global Error Handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"error": "Internal Server Error", "message": "The pilot encountered turbulence. Please check your input data."},
    )

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_version": "1.0",
        "model_source": model_source,
        "uptime": round(time.time() - start_time, 2)
    }

MODEL_METRICS = {
    "mae": 1.9941,
    "rmse": 2.8738,
    "r2": 0.2630
}
MODEL_FEATURES = [
    "trip_distance", "fare_amount", "passenger_count",
    "pickup_hour", "pickup_day_of_week", "is_weekend",
    "trip_duration_minutes", "log_trip_distance"
]

@app.get("/model/info")
def model_info():
    return {
        "model_name": "taxi-tip-regressor",
        "version": "1.0",
        "source": model_source,
        "feature_names": MODEL_FEATURES,
        "training_metrics": MODEL_METRICS
    }
    

@app.post("/predict")
def predict(trip: TaxiTrip): 
    # 1. Convert input to DataFrame
    df = pd.DataFrame([trip.model_dump()]) 
    
    # 2. FEATURE ENGINEERING (Required by the model)
    df['is_weekend'] = df['pickup_day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    df['log_trip_distance'] = np.log1p(df['trip_distance'])
    if 'trip_duration_minutes' not in df.columns:
        df['trip_duration_minutes'] = df['trip_distance'] * 2.0 
    
    # 3. Predict
    raw_pred = model.predict(df)[0]
    pred = np.expm1(raw_pred)

    return {
        "prediction_id": str(uuid.uuid4()),
        "predicted_tip": round(float(pred), 2),
        "model_version": "1.0",
    }
    
@app.post("/predict/batch")
def batch(payload: BatchRequest): 
    # 1. Convert batch inputs to DataFrame
    df = pd.DataFrame([r.model_dump() for r in payload.records])
    
    # 2. FEATURE ENGINEERING (Applied to the whole batch at once)
    df['is_weekend'] = df['pickup_day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
    df['log_trip_distance'] = np.log1p(df['trip_distance'])
    if 'trip_duration_minutes' not in df.columns:
        df['trip_duration_minutes'] = df['trip_distance'] * 2.0 
    
    # 3. Predict
    preds = np.expm1(model.predict(df))
    
    return {
        "count": len(preds),
        "predictions": [round(float(p), 2) for p in preds]
    }