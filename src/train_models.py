"""Train & evaluate ML models for Ahmedabad congestion prediction and accident risk analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_generator import DATASET_PATH, generate_ahmedabad_dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
CONGESTION_MODEL_PATH = MODELS_DIR / "congestion_model.joblib"
ACCIDENT_RISK_MODEL_PATH = MODELS_DIR / "accident_risk_model.joblib"
METRICS_PATH = DATA_DIR / "model_metrics.json"

# Features known at forecast / planning time (no target leakage!)
FEATURE_COLUMNS: List[str] = [
    "junction_id",
    "road_type",
    "zone",
    "month",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_night",
    "is_festival_day",
    "is_stadium_event_day",
    "lanes",
    "speed_limit_kmph",
    "has_brts",
    "has_metro_nearby",
    "is_official_blackspot",
    "waterlogging_prone",
    "lighting_quality",
    "pedestrian_density_index",
    "weather_condition",
    "rainfall_mm",
    "temperature_c",
    "visibility_km",
    "roadwork_active",
    "signal_fault",
    "heavy_vehicle_share",
    "two_wheeler_share",
]

CATEGORICAL_FEATURES = ["junction_id", "road_type", "zone", "weather_condition"]
NUMERIC_FEATURES = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def _compute_feature_importance(pipe: Pipeline, X_val: pd.DataFrame, y_val: pd.Series) -> List[Dict[str, Any]]:
    perm = permutation_importance(pipe, X_val, y_val, n_repeats=5, random_state=42, n_jobs=-1)
    rows = []
    for name, imp in zip(X_val.columns, perm.importances_mean):
        rows.append({"feature": name, "importance": round(float(max(0.0, imp)), 4)})
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows[:12]


def train_and_evaluate(dataset_path: Path = DATASET_PATH) -> Dict[str, Any]:
    if not dataset_path.exists():
        df = generate_ahmedabad_dataset(save=True)
    else:
        df = pd.read_csv(dataset_path)

    X = df[FEATURE_COLUMNS].copy()
    y_cong = df["congestion_index"]
    y_speed = df["avg_speed_kmph"]
    y_risk = df["accident_risk_score"]
    y_incident = df["incident_occurred"]

    X_train, X_test, y_cong_tr, y_cong_te, y_spd_tr, y_spd_te, y_rsk_tr, y_rsk_te, y_inc_tr, y_inc_te = (
        train_test_split(
            X, y_cong, y_speed, y_risk, y_incident,
            test_size=0.2,
            random_state=42,
            stratify=df["accident_risk_level"],
        )
    )

    # 1. Congestion & Speed Predictors
    cong_pipe = Pipeline([
        ("prep", _build_preprocessor()),
        ("model", HistGradientBoostingRegressor(max_iter=220, max_depth=8, learning_rate=0.07, random_state=42)),
    ])
    cong_pipe.fit(X_train, y_cong_tr)
    cong_pred = np.clip(cong_pipe.predict(X_test), 0.0, 100.0)

    speed_pipe = Pipeline([
        ("prep", _build_preprocessor()),
        ("model", HistGradientBoostingRegressor(max_iter=180, max_depth=8, learning_rate=0.07, random_state=42)),
    ])
    speed_pipe.fit(X_train, y_spd_tr)
    speed_pred = np.clip(speed_pipe.predict(X_test), 5.0, 90.0)

    # 2. Accident Risk Regressor & Incident Classifier
    risk_pipe = Pipeline([
        ("prep", _build_preprocessor()),
        ("model", HistGradientBoostingRegressor(max_iter=220, max_depth=8, learning_rate=0.07, random_state=42)),
    ])
    risk_pipe.fit(X_train, y_rsk_tr)
    risk_pred = np.clip(risk_pipe.predict(X_test), 0.0, 100.0)

    inc_pipe = Pipeline([
        ("prep", _build_preprocessor()),
        ("model", HistGradientBoostingClassifier(max_iter=180, max_depth=7, learning_rate=0.07, random_state=42)),
    ])
    inc_pipe.fit(X_train, y_inc_tr)
    inc_prob = inc_pipe.predict_proba(X_test)[:, 1]
    inc_pred = (inc_prob >= 0.5).astype(int)

    # Derived categorical evaluation for Congestion & Risk Levels
    def _cong_lvl(arr: np.ndarray) -> List[str]:
        return ["Low" if v < 30 else "Moderate" if v < 55 else "High" if v < 78 else "Severe" for v in arr]

    def _risk_lvl(arr: np.ndarray) -> List[str]:
        return ["Low" if v < 28 else "Moderate" if v < 52 else "High" if v < 74 else "Critical" for v in arr]

    cong_lvl_acc = accuracy_score(_cong_lvl(y_cong_te.to_numpy()), _cong_lvl(cong_pred))
    risk_lvl_acc = accuracy_score(_risk_lvl(y_rsk_te.to_numpy()), _risk_lvl(risk_pred))

    # Subsample X_test for fast permutation importance
    sample_idx = np.random.default_rng(42).choice(len(X_test), size=min(2500, len(X_test)), replace=False)
    X_imp = X_test.iloc[sample_idx]
    cong_imp = _compute_feature_importance(cong_pipe, X_imp, y_cong_te.iloc[sample_idx])
    risk_imp = _compute_feature_importance(risk_pipe, X_imp, y_rsk_te.iloc[sample_idx])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump({"congestion_model": cong_pipe, "speed_model": speed_pipe, "features": FEATURE_COLUMNS}, CONGESTION_MODEL_PATH)
    joblib.dump({"risk_model": risk_pipe, "incident_model": inc_pipe, "features": FEATURE_COLUMNS}, ACCIDENT_RISK_MODEL_PATH)

    # Junction-level aggregated analytics from full dataset
    junction_summary = (
        df.groupby(["junction_id", "junction_name", "corridor", "zone", "road_type", "is_official_blackspot"], as_index=False)
        .agg(
            avg_congestion=("congestion_index", "mean"),
            peak_congestion=("congestion_index", "max"),
            avg_speed_kmph=("avg_speed_kmph", "mean"),
            avg_risk_score=("accident_risk_score", "mean"),
            max_risk_score=("accident_risk_score", "max"),
            incident_rate_pct=("incident_occurred", lambda s: round(float(s.mean() * 100.0), 2)),
            high_risk_hours_pct=("accident_risk_level", lambda s: round(float(s.isin(["High", "Critical"]).mean() * 100.0), 1)),
        )
        .sort_values("avg_risk_score", ascending=False)
    )
    for col in ("avg_congestion", "peak_congestion", "avg_speed_kmph", "avg_risk_score", "max_risk_score"):
        junction_summary[col] = junction_summary[col].round(1)

    hourly_profile = (
        df.groupby("hour", as_index=False)
        .agg(
            avg_congestion=("congestion_index", "mean"),
            avg_risk_score=("accident_risk_score", "mean"),
            avg_speed_kmph=("avg_speed_kmph", "mean"),
            avg_vehicles=("vehicle_count", "mean"),
        )
        .round(1)
    )

    metrics: Dict[str, Any] = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "junctions_count": int(df["junction_id"].nunique()),
        "congestion_model": {
            "algorithm": "HistGradientBoostingRegressor",
            "mae": round(float(mean_absolute_error(y_cong_te, cong_pred)), 3),
            "rmse": round(float(root_mean_squared_error(y_cong_te, cong_pred)), 3),
            "r2": round(float(r2_score(y_cong_te, cong_pred)), 4),
            "level_accuracy": round(float(cong_lvl_acc), 4),
            "top_features": cong_imp,
        },
        "speed_model": {
            "algorithm": "HistGradientBoostingRegressor",
            "mae": round(float(mean_absolute_error(y_spd_te, speed_pred)), 3),
            "rmse": round(float(root_mean_squared_error(y_spd_te, speed_pred)), 3),
            "r2": round(float(r2_score(y_spd_te, speed_pred)), 4),
        },
        "accident_risk_model": {
            "algorithm": "HistGradientBoostingRegressor",
            "mae": round(float(mean_absolute_error(y_rsk_te, risk_pred)), 3),
            "rmse": round(float(root_mean_squared_error(y_rsk_te, risk_pred)), 3),
            "r2": round(float(r2_score(y_rsk_te, risk_pred)), 4),
            "level_accuracy": round(float(risk_lvl_acc), 4),
            "top_features": risk_imp,
        },
        "incident_classifier": {
            "algorithm": "HistGradientBoostingClassifier",
            "roc_auc": round(float(roc_auc_score(y_inc_te, inc_prob)), 4),
            "accuracy": round(float(accuracy_score(y_inc_te, inc_pred)), 4),
            "f1": round(float(f1_score(y_inc_te, inc_pred)), 4),
        },
        "junction_summary": junction_summary.to_dict(orient="records"),
        "hourly_profile": hourly_profile.to_dict(orient="records"),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    summary = train_and_evaluate()
    print("Training complete!")
    print("Congestion R2:", summary["congestion_model"]["r2"], "MAE:", summary["congestion_model"]["mae"])
    print("Speed R2:", summary["speed_model"]["r2"], "MAE:", summary["speed_model"]["mae"])
    print("Accident Risk R2:", summary["accident_risk_model"]["r2"], "MAE:", summary["accident_risk_model"]["mae"])
    print("Incident ROC-AUC:", summary["incident_classifier"]["roc_auc"])
