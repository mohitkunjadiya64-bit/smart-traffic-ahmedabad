"""End-to-end tests for Ahmedabad Smart Traffic & Accident Risk project."""

from fastapi.testclient import TestClient
import pandas as pd

from app.main import app
from src.config import AHMEDABAD_JUNCTIONS
from src.data_generator import DATASET_PATH
from src.predictor import AhmedabadTrafficPredictor


client = TestClient(app)


def test_ahmedabad_junctions_geography():
    assert len(AHMEDABAD_JUNCTIONS) == 17
    for j in AHMEDABAD_JUNCTIONS:
        assert 22.90 <= j.latitude <= 23.20
        assert 72.45 <= j.longitude <= 72.70
        assert j.speed_limit_kmph >= 35


def test_dataset_exists_and_valid():
    assert DATASET_PATH.exists()
    df = pd.read_csv(DATASET_PATH)
    assert len(df) == 36720
    assert df["junction_id"].nunique() == 17
    assert df["congestion_index"].between(0, 100).all()
    assert df["accident_risk_score"].between(0, 100).all()
    assert set(df["congestion_level"].unique()) == {"Low", "Moderate", "High", "Severe"}
    assert set(df["accident_risk_level"].unique()) == {"Low", "Moderate", "High", "Critical"}


def test_model_metrics_and_domain_behavior():
    predictor = AhmedabadTrafficPredictor()
    metrics = predictor.get_metrics()
    assert metrics["congestion_model"]["r2"] >= 0.90
    assert metrics["accident_risk_model"]["r2"] >= 0.90
    assert metrics["incident_classifier"]["roc_auc"] >= 0.80

    # Evening rush should have much higher congestion than 3 AM
    rush = predictor.predict_single("AMD-SGH-01", hour=19, day_of_week=2, month=2, weather_condition="Clear")
    night = predictor.predict_single("AMD-SGH-01", hour=3, day_of_week=2, month=2, weather_condition="Clear")
    assert rush["prediction"]["congestion_index"] > night["prediction"]["congestion_index"] + 30.0

    # Monsoon heavy rain + signal fault at Odhav blackspot should be high/critical risk
    hazard = predictor.predict_single(
        "AMD-SPR-02", hour=18, day_of_week=3, month=7,
        weather_condition="Heavy Rain", rainfall_mm=55.0, signal_fault=1,
    )
    calm = predictor.predict_single(
        "AMD-ART-02", hour=11, day_of_week=6, month=2,
        weather_condition="Clear", rainfall_mm=0.0, signal_fault=0,
    )
    assert hazard["prediction"]["accident_risk_score"] > calm["prediction"]["accident_risk_score"] + 25.0
    assert hazard["prediction"]["high_risk_alert"] is True


def test_api_endpoints():
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Ahmedabad Smart Traffic" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["junctions_loaded"] == 17

    r_junc = client.get("/api/junctions")
    assert r_junc.status_code == 200
    assert len(r_junc.json()["junctions"]) == 17

    r_pred = client.post(
        "/api/predict",
        json={
            "junction_id": "AMD-SGH-02",
            "hour": 19,
            "day_of_week": 2,
            "month": 7,
            "weather_condition": "Heavy Rain",
            "rainfall_mm": 40,
        },
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert "prediction" in body
    assert len(body["risk_factors"]) >= 1
    assert len(body["recommended_actions"]) >= 1

    r_city = client.post(
        "/api/citywide",
        json={"hour": 19, "day_of_week": 2, "month": 7, "weather_condition": "Clear"},
    )
    assert r_city.status_code == 200
    assert len(r_city.json()["junctions"]) == 17

    r_fc = client.get("/api/forecast/AMD-SGH-02?day_of_week=2&month=7&weather_condition=Clear")
    assert r_fc.status_code == 200
    assert len(r_fc.json()["forecast"]) == 24

    r_bad = client.get("/api/forecast/INVALID-ID")
    assert r_bad.status_code == 404
