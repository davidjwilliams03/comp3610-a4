# Taxi Tip Prediction Service (COMP 3610 - Assignment 4)

This project provides a production-ready REST API for predicting taxi tips using a machine learning model. It includes MLflow experiment tracking, a FastAPI service with validation, and Docker orchestration.

## Prerequisites
* **Docker & Docker Compose**
* **Python 3.11+**
* **Model Artifact:** Ensure `best_pipeline.pkl` is located in the `models/` directory.

## Getting Started

### 1. Build and Run the API
To build the container and start the service:
```bash
docker-compose up --build