"""FastAPI server for Smart Traffic Prediction & Accident Risk Analysis (Ahmedabad, Gujarat)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import get_junctions_dicts
from src.predictor import AhmedabadTrafficPredictor

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Ahmedabad Smart Traffic & Accident Risk API",
    description="ML-powered congestion forecasting and accident risk analysis for Ahmedabad, Gujarat corridors.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = AhmedabadTrafficPredictor()


class SinglePredictionRequest(BaseModel):
    junction_id: str = Field(..., examples=["AMD-SGH-02"])
    hour: int = Field(19, ge=0, le=23)
    day_of_week: int = Field(2, ge=0, le=6, description="0=Monday .. 6=Sunday")
    month: int = Field(7, ge=1, le=12)
    weather_condition: str = Field("Clear", pattern="^(Clear|Cloudy|Light Rain|Heavy Rain|Fog/Haze)$")
    rainfall_mm: Optional[float] = Field(None, ge=0.0, le=150.0)
    temperature_c: Optional[float] = Field(None, ge=5.0, le=50.0)
    visibility_km: Optional[float] = Field(None, ge=0.2, le=15.0)
    is_festival_day: int = Field(0, ge=0, le=1)
    is_stadium_event_day: int = Field(0, ge=0, le=1)
    roadwork_active: int = Field(0, ge=0, le=1)
    signal_fault: int = Field(0, ge=0, le=1)
    heavy_vehicle_share: Optional[float] = Field(None, ge=0.0, le=0.8)
    two_wheeler_share: Optional[float] = Field(None, ge=0.0, le=0.9)


class CitywideScenarioRequest(BaseModel):
    hour: int = Field(19, ge=0, le=23)
    day_of_week: int = Field(2, ge=0, le=6)
    month: int = Field(7, ge=1, le=12)
    weather_condition: str = Field("Clear", pattern="^(Clear|Cloudy|Light Rain|Heavy Rain|Fog/Haze)$")
    rainfall_mm: Optional[float] = Field(None, ge=0.0, le=150.0)
    is_festival_day: int = Field(0, ge=0, le=1)
    is_stadium_event_day: int = Field(0, ge=0, le=1)
    roadwork_junctions: List[str] = Field(default_factory=list)
    signal_fault_junctions: List[str] = Field(default_factory=list)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def read_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict:
    metrics = predictor.get_metrics()
    return {
        "status": "ok",
        "city": "Ahmedabad, Gujarat",
        "junctions_loaded": len(get_junctions_dicts()),
        "models_ready": True,
        "dataset_rows": metrics.get("dataset_rows", 0),
    }


@app.get("/api/junctions")
def list_junctions() -> dict:
    return {"junctions": get_junctions_dicts()}


@app.get("/api/analytics")
def get_analytics() -> dict:
    return predictor.get_metrics()


@app.post("/api/predict")
def predict_junction(payload: SinglePredictionRequest) -> dict:
    try:
        return predictor.predict_single(**payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/citywide")
def predict_citywide(payload: CitywideScenarioRequest) -> dict:
    return predictor.predict_citywide(**payload.model_dump())


@app.get("/api/forecast/{junction_id}")
def forecast_24h(
    junction_id: str,
    day_of_week: int = Query(2, ge=0, le=6),
    month: int = Query(7, ge=1, le=12),
    weather_condition: str = Query("Clear", pattern="^(Clear|Cloudy|Light Rain|Heavy Rain|Fog/Haze)$"),
    rainfall_mm: Optional[float] = Query(None, ge=0.0, le=150.0),
    is_festival_day: int = Query(0, ge=0, le=1),
    is_stadium_event_day: int = Query(0, ge=0, le=1),
    roadwork_active: int = Query(0, ge=0, le=1),
) -> dict:
    try:
        series = predictor.forecast_24h(
            junction_id=junction_id,
            day_of_week=day_of_week,
            month=month,
            weather_condition=weather_condition,
            rainfall_mm=rainfall_mm,
            is_festival_day=is_festival_day,
            is_stadium_event_day=is_stadium_event_day,
            roadwork_active=roadwork_active,
        )
        return {"junction_id": junction_id, "forecast": series}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
