"""Single-command launcher for Ahmedabad Smart Traffic & Accident Risk Analysis."""

from __future__ import annotations

import uvicorn

from src.data_generator import DATASET_PATH, generate_ahmedabad_dataset
from src.train_models import (
    ACCIDENT_RISK_MODEL_PATH,
    CONGESTION_MODEL_PATH,
    METRICS_PATH,
    train_and_evaluate,
)


def bootstrap() -> None:
    if not DATASET_PATH.exists():
        print("[bootstrap] Generating Ahmedabad traffic & accident dataset...")
        generate_ahmedabad_dataset(save=True)
    if (
        not CONGESTION_MODEL_PATH.exists()
        or not ACCIDENT_RISK_MODEL_PATH.exists()
        or not METRICS_PATH.exists()
    ):
        print("[bootstrap] Training ML congestion and accident risk models...")
        train_and_evaluate()


if __name__ == "__main__":
    bootstrap()
    uvicorn.run("app.main:app", host="127.0.0.1", port=8050, reload=False)
