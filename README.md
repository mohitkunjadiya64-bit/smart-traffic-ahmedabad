# Smart Traffic Prediction & Accident Risk Analysis — Ahmedabad, Gujarat

An end-to-end machine learning and interactive geospatial command center for predicting urban traffic congestion and identifying high-risk accident conditions across **17 real junctions and corridors in Ahmedabad, Gujarat**.

## Ahmedabad Corridors & Blackspots Modeled
- **S.G. Highway**: Thaltej Crossroads, Iskcon Crossroads, Pakwan Crossroads, Prahladnagar Crossroads, Sarkhej Crossroads
- **S.P. Ring Road**: Vaishnodevi Circle, Odhav Ring Road Junction, Naroda Patiya Circle, Narol Circle
- **132 Feet Ring Road & Ashram Road**: Shivranjani Crossroads, Nehrunagar Crossroads, Helmet Circle (Memnagar), Income Tax Circle, Paldi Crossroads
- **Walled City & Transit Hubs**: Kalupur Railway Station Circle, Geeta Mandir ST Terminus, Visat Circle (Sabarmati / Motera)

Domain features incorporate Ahmedabad-specific traffic physics:
- Intense 6:00–9:00 PM evening commercial peak & weekday/weekend splits
- Monsoon downpours (June–September) and waterlogging-prone intersections/underpasses
- Late-night heavy freight surges on S.P. Ring Road & S.G. Highway combined with lighting quality
- BRTS/AMTS corridor friction, pedestrian density, winter fog, roadwork, signal faults, Uttarayan/Navratri/Diwali surges, and Motera Stadium event days

## Project Structure
```text
smart-traffic-ahmedabad/
├── run.py                      # Single-command bootstrap + FastAPI server (port 8050)
├── requirements.txt
├── src/
│   ├── config.py               # 17 Ahmedabad junction profiles & GPS coordinates
│   ├── data_generator.py       # Generates 36,720 hourly junction-telemetry rows
│   ├── train_models.py         # Trains & evaluates 4 scikit-learn HistGradientBoosting models
│   └── predictor.py            # Inference engine, risk drivers & mitigation recommendations
├── app/
│   ├── main.py                 # FastAPI REST API + static dashboard
│   └── static/                 # Leaflet map + Chart.js 24h forecast + live simulator
├── data/                       # Generated CSV, junctions JSON, and evaluation metrics
├── models/                     # Trained .joblib model bundles
└── tests/
    └── test_pipeline.py        # Pytest verification suite
```

## Quick Start
```bash
cd smart-traffic-ahmedabad
python run.py
```
Then open **http://127.0.0.1:8050** in your browser.

## Run Tests
```bash
cd smart-traffic-ahmedabad
pytest -v
```
