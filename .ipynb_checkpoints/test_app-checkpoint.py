from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert "model_loaded" in r.json()

def test_predict_valid():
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
    payload = {
        "trip_distance": -1
    }

    r = client.post("/predict", json=payload)
    assert r.status_code == 422

def test_batch():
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
            },
            {
                "trip_distance": 8.0,
                "fare_amount": 25.0,
                "passenger_count": 3,
                "pickup_hour": 20,
                "pickup_day_of_week": 5,
                "is_weekend": 1,
                "trip_duration_minutes": 30.0,
                "log_trip_distance": 2.19
            }
        ]
    }

    r = client.post("/predict/batch", json=payload)
    assert r.status_code == 200
    assert r.json()["count"] == 2