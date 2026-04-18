from fastapi.testclient import TestClient
from app import app

# Using 'with' as a context manager ensures the 'lifespan' 
# (where your model loads) is actually executed.
def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        # Check your app.py for the actual key name (you used 'model_loaded' earlier)
        assert "status" in r.json() 
        assert r.json()["status"] == "healthy" 

def test_predict_valid():
    with TestClient(app) as client:
        payload = {
            "trip_distance": 4.2,
            "fare_amount": 18.0,
            "passenger_count": 2,
            "pickup_hour": 15,
            "pickup_day_of_week": 3,
            "is_weekend": 0,
            "trip_duration_minutes": 15.0,
            "log_trip_distance": 1.64
        }
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
        assert "predicted_tip" in r.json()

def test_predict_invalid():
    with TestClient(app) as client:
        # Sending missing required fields to trigger 422
        payload = {"trip_distance": -1} 
        r = client.post("/predict", json=payload)
        assert r.status_code == 422

def test_batch():
    with TestClient(app) as client:
        payload = {
            "records": [
                {
                    "trip_distance": 2.5,
                    "fare_amount": 10.0,
                    "passenger_count": 1,
                    "pickup_hour": 10,
                    "pickup_day_of_week": 1,
                    "is_weekend": 0,
                    "trip_duration_minutes": 8.0,
                    "log_trip_distance": 1.25
                }
            ]
        }
        r = client.post("/predict/batch", json=payload)
        assert r.status_code == 200
        assert r.json()["count"] == 1

def test_edge_case_extreme_values():
    with TestClient(app) as client:
        # Extremely high fare
        payload = {
            "trip_distance": 0.1,
            "fare_amount": 499.99,
            "passenger_count": 1,
            "pickup_hour": 0,
            "pickup_day_of_week": 0,
        }
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
        assert "predicted_tip" in r.json()

def test_zero_distance_rejected():
    with TestClient(app) as client:
        payload = {
            "trip_distance": 0,  # gt=0 means 0 is invalid
            "fare_amount": 5.0,
            "passenger_count": 1,
            "pickup_hour": 10,
            "pickup_day_of_week": 2,
        }
        r = client.post("/predict", json=payload)
        assert r.status_code == 422

def test_batch_too_large():
    with TestClient(app) as client:
        record = {"trip_distance": 2.0, "fare_amount": 10.0, "passenger_count": 1, "pickup_hour": 10, "pickup_day_of_week": 1}
        payload = {"records": [record] * 101}
        r = client.post("/predict/batch", json=payload)
        assert r.status_code == 422