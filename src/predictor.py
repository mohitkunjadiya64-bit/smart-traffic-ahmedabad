"""Inference, risk-factor explanation, and mitigation engine for Ahmedabad junctions."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from .config import AHMEDABAD_JUNCTIONS, JUNCTION_BY_ID, JunctionProfile
from .train_models import (
    ACCIDENT_RISK_MODEL_PATH,
    CONGESTION_MODEL_PATH,
    FEATURE_COLUMNS,
    METRICS_PATH,
    train_and_evaluate,
)


def _congestion_label(score: float) -> str:
    if score < 30:
        return "Low"
    if score < 55:
        return "Moderate"
    if score < 78:
        return "High"
    return "Severe"


def _risk_label(score: float) -> str:
    if score < 28:
        return "Low"
    if score < 52:
        return "Moderate"
    if score < 74:
        return "High"
    return "Critical"


class AhmedabadTrafficPredictor:
    """Loads trained congestion & accident risk models and produces actionable predictions."""

    def __init__(self) -> None:
        if not CONGESTION_MODEL_PATH.exists() or not ACCIDENT_RISK_MODEL_PATH.exists():
            train_and_evaluate()

        cong_bundle = joblib.load(CONGESTION_MODEL_PATH)
        risk_bundle = joblib.load(ACCIDENT_RISK_MODEL_PATH)

        self.cong_model = cong_bundle["congestion_model"]
        self.speed_model = cong_bundle["speed_model"]
        self.risk_model = risk_bundle["risk_model"]
        self.incident_model = risk_bundle["incident_model"]
        self.features = cong_bundle.get("features", FEATURE_COLUMNS)

        self._metrics_cache: Optional[Dict[str, Any]] = None

    def get_metrics(self) -> Dict[str, Any]:
        if self._metrics_cache is None and METRICS_PATH.exists():
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                self._metrics_cache = json.load(f)
        return self._metrics_cache or {}

    @staticmethod
    def _default_heavy_and_2w_shares(junction: JunctionProfile, hour: int, rainfall_mm: float) -> tuple[float, float]:
        is_night = hour >= 22 or hour <= 5
        heavy = junction.heavy_vehicle_share * (1.85 if is_night else 0.72)
        heavy = float(np.clip(heavy, 0.03, 0.68))
        two_w = junction.two_wheeler_share * (0.72 if rainfall_mm > 15.0 else 1.0)
        two_w = float(np.clip(two_w, 0.18, 0.72))
        return round(heavy, 3), round(two_w, 3)

    @staticmethod
    def _derive_visibility_and_temp(weather_condition: str, month: int, hour: int) -> tuple[float, float]:
        monthly_mean_temp = {
            1: 21.0, 2: 24.0, 3: 29.0, 4: 34.0, 5: 37.5, 6: 35.0,
            7: 30.5, 8: 29.5, 9: 30.5, 10: 29.5, 11: 25.5, 12: 22.0,
        }.get(month, 30.0)
        temp_c = round(float(np.clip(monthly_mean_temp - 5.5 * np.cos((hour - 15) * np.pi / 12.0), 12.0, 46.0)), 1)
        vis_map = {
            "Clear": 9.4,
            "Cloudy": 7.8,
            "Light Rain": 5.0,
            "Heavy Rain": 2.2,
            "Fog/Haze": 1.4,
        }
        return vis_map.get(weather_condition, 8.5), temp_c

    def _build_feature_row(
        self,
        junction: JunctionProfile,
        hour: int,
        day_of_week: int,
        month: int,
        weather_condition: str,
        rainfall_mm: Optional[float] = None,
        temperature_c: Optional[float] = None,
        visibility_km: Optional[float] = None,
        is_festival_day: int = 0,
        is_stadium_event_day: int = 0,
        roadwork_active: int = 0,
        signal_fault: int = 0,
        heavy_vehicle_share: Optional[float] = None,
        two_wheeler_share: Optional[float] = None,
    ) -> Dict[str, Any]:
        is_weekend = int(day_of_week >= 5)
        is_night = int(hour >= 22 or hour <= 5)

        if rainfall_mm is None:
            rainfall_mm = 32.0 if weather_condition == "Heavy Rain" else 6.0 if weather_condition == "Light Rain" else 0.0

        default_vis, default_temp = self._derive_visibility_and_temp(weather_condition, month, hour)
        vis = float(visibility_km) if visibility_km is not None else default_vis
        temp = float(temperature_c) if temperature_c is not None else default_temp

        def_heavy, def_2w = self._default_heavy_and_2w_shares(junction, hour, float(rainfall_mm))
        heavy = float(heavy_vehicle_share) if heavy_vehicle_share is not None else def_heavy
        two_w = float(two_wheeler_share) if two_wheeler_share is not None else def_2w

        return {
            "junction_id": junction.junction_id,
            "road_type": junction.road_type,
            "zone": junction.zone,
            "month": int(month),
            "hour": int(hour),
            "day_of_week": int(day_of_week),
            "is_weekend": is_weekend,
            "is_night": is_night,
            "is_festival_day": int(is_festival_day),
            "is_stadium_event_day": int(is_stadium_event_day),
            "lanes": junction.lanes,
            "speed_limit_kmph": junction.speed_limit_kmph,
            "has_brts": int(junction.has_brts),
            "has_metro_nearby": int(junction.has_metro_nearby),
            "is_official_blackspot": int(junction.is_official_blackspot),
            "waterlogging_prone": int(junction.waterlogging_prone),
            "lighting_quality": junction.lighting_quality,
            "pedestrian_density_index": junction.pedestrian_density_index,
            "weather_condition": weather_condition,
            "rainfall_mm": float(rainfall_mm),
            "temperature_c": temp,
            "visibility_km": vis,
            "roadwork_active": int(roadwork_active),
            "signal_fault": int(signal_fault),
            "heavy_vehicle_share": heavy,
            "two_wheeler_share": two_w,
        }

    @staticmethod
    def _explain_and_recommend(
        junction: JunctionProfile,
        row: Dict[str, Any],
        cong_score: float,
        speed_kmph: float,
        risk_score: float,
    ) -> tuple[List[str], List[str]]:
        factors: List[str] = []
        actions: List[str] = []

        if junction.is_official_blackspot:
            factors.append(f"Official Ahmedabad accident blackspot ({junction.corridor})")
        if row["rainfall_mm"] >= 15.0:
            if junction.waterlogging_prone:
                factors.append(f"Heavy monsoon rain ({row['rainfall_mm']:.0f} mm) + waterlogging-prone stretch")
                actions.append("Deploy AMC storm-water drainage pumps & route diversions around underpass/service roads")
            else:
                factors.append(f"Heavy rain ({row['rainfall_mm']:.0f} mm) reducing tyre traction & visibility")
                actions.append("Activate variable speed limit signs (-15 km/h) and wet-road hazard beacons")
        elif row["rainfall_mm"] > 0:
            factors.append(f"Wet pavement from light rain ({row['rainfall_mm']:.1f} mm)")

        if row["visibility_km"] < 3.0:
            factors.append(f"Low visibility ({row['visibility_km']:.1f} km)")
            actions.append("Switch on high-mast reflective corridor lighting & fog warning strobes")

        if row["is_night"] and row["heavy_vehicle_share"] >= 0.25:
            factors.append(
                f"Night-time heavy freight mix ({row['heavy_vehicle_share']*100:.0f}% trucks/dumpers) at higher speeds"
            )
            actions.append("Enforce ANPR/speed-camera checks and restrict heavy freight to outer lanes")
        elif row["is_night"] and junction.lighting_quality < 0.7:
            factors.append("Sub-optimal night street lighting along high-speed corridor")
            actions.append("Prioritize LED mast maintenance & high-visibility median chevrons")

        if row["signal_fault"]:
            factors.append("Active traffic signal malfunction")
            actions.append("Dispatch Ahmedabad Traffic Police manual control squad immediately")
        if row["roadwork_active"]:
            factors.append("Active roadwork / metro-feeder lane bottleneck")
            actions.append("Place reflective barricades 150m upstream & broadcast alternate corridor via AMTS/Google feed")

        if cong_score >= 75:
            factors.append(f"Severe corridor saturation (~{speed_kmph:.0f} km/h avg speed)")
            actions.append("Extend green-phase cycle on primary arterial & trigger dynamic signal synchronization")
        elif cong_score >= 55:
            factors.append(f"Peak-hour queue buildup (~{speed_kmph:.0f} km/h avg speed)")
            actions.append("Enable adaptive ITMS green-wave timing for peak directional flow")

        if junction.pedestrian_density_index >= 0.75 and not row["is_night"]:
            factors.append("High pedestrian & two-wheeler crossing density")
            actions.append("Enforce dedicated pedestrian crossing phase & BRTS feeder lane discipline")

        if row["is_festival_day"]:
            factors.append("Ahmedabad festival/holiday surge traffic")
        if row["is_stadium_event_day"] and junction.junction_id == "AMD-SPR-05":
            factors.append("Narendra Modi Stadium / Motera event outflow")
            actions.append("Activate Motera stadium dispersal plan & Metro frequency boost")

        if not factors:
            factors.append("Normal off-peak urban traffic flow within corridor capacity")
        if not actions:
            if risk_score >= 52:
                actions.append("Maintain CCTV monitoring and enforce speed limit compliance")
            else:
                actions.append("Standard ITMS signal timing; no special intervention required")

        return factors[:5], actions[:4]

    def predict_single(
        self,
        junction_id: str,
        hour: int,
        day_of_week: int,
        month: int,
        weather_condition: str = "Clear",
        rainfall_mm: Optional[float] = None,
        temperature_c: Optional[float] = None,
        visibility_km: Optional[float] = None,
        is_festival_day: int = 0,
        is_stadium_event_day: int = 0,
        roadwork_active: int = 0,
        signal_fault: int = 0,
        heavy_vehicle_share: Optional[float] = None,
        two_wheeler_share: Optional[float] = None,
    ) -> Dict[str, Any]:
        if junction_id not in JUNCTION_BY_ID:
            raise ValueError(f"Unknown Ahmedabad junction_id: {junction_id}")
        junction = JUNCTION_BY_ID[junction_id]
        row = self._build_feature_row(
            junction=junction,
            hour=hour,
            day_of_week=day_of_week,
            month=month,
            weather_condition=weather_condition,
            rainfall_mm=rainfall_mm,
            temperature_c=temperature_c,
            visibility_km=visibility_km,
            is_festival_day=is_festival_day,
            is_stadium_event_day=is_stadium_event_day,
            roadwork_active=roadwork_active,
            signal_fault=signal_fault,
            heavy_vehicle_share=heavy_vehicle_share,
            two_wheeler_share=two_wheeler_share,
        )
        X_in = pd.DataFrame([row])[self.features]
        cong = float(np.clip(self.cong_model.predict(X_in)[0], 0.0, 100.0))
        speed = float(np.clip(self.speed_model.predict(X_in)[0], 5.0, 90.0))
        risk = float(np.clip(self.risk_model.predict(X_in)[0], 0.0, 100.0))
        inc_prob = float(np.clip(self.incident_model.predict_proba(X_in)[0, 1], 0.0, 1.0))

        factors, actions = self._explain_and_recommend(junction, row, cong, speed, risk)

        return {
            "junction": asdict(junction),
            "inputs": row,
            "prediction": {
                "congestion_index": round(cong, 1),
                "congestion_level": _congestion_label(cong),
                "predicted_speed_kmph": round(speed, 1),
                "accident_risk_score": round(risk, 1),
                "accident_risk_level": _risk_label(risk),
                "incident_probability_pct": round(inc_prob * 100.0, 1),
                "high_risk_alert": risk >= 52.0 or inc_prob >= 0.35,
            },
            "risk_factors": factors,
            "recommended_actions": actions,
        }

    def predict_citywide(
        self,
        hour: int,
        day_of_week: int,
        month: int,
        weather_condition: str = "Clear",
        rainfall_mm: Optional[float] = None,
        is_festival_day: int = 0,
        is_stadium_event_day: int = 0,
        roadwork_junctions: Optional[List[str]] = None,
        signal_fault_junctions: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        roadwork_set = set(roadwork_junctions or [])
        fault_set = set(signal_fault_junctions or [])

        rows = []
        for j in AHMEDABAD_JUNCTIONS:
            rows.append(
                self._build_feature_row(
                    junction=j,
                    hour=hour,
                    day_of_week=day_of_week,
                    month=month,
                    weather_condition=weather_condition,
                    rainfall_mm=rainfall_mm,
                    is_festival_day=is_festival_day,
                    is_stadium_event_day=is_stadium_event_day,
                    roadwork_active=int(j.junction_id in roadwork_set),
                    signal_fault=int(j.junction_id in fault_set),
                )
            )
        X_in = pd.DataFrame(rows)[self.features]
        congs = np.clip(self.cong_model.predict(X_in), 0.0, 100.0)
        speeds = np.clip(self.speed_model.predict(X_in), 5.0, 90.0)
        risks = np.clip(self.risk_model.predict(X_in), 0.0, 100.0)
        inc_probs = np.clip(self.incident_model.predict_proba(X_in)[:, 1], 0.0, 1.0)

        results = []
        for idx, j in enumerate(AHMEDABAD_JUNCTIONS):
            c = float(congs[idx])
            s = float(speeds[idx])
            r = float(risks[idx])
            p = float(inc_probs[idx])
            factors, actions = self._explain_and_recommend(j, rows[idx], c, s, r)
            results.append({
                "junction_id": j.junction_id,
                "name": j.name,
                "corridor": j.corridor,
                "zone": j.zone,
                "road_type": j.road_type,
                "latitude": j.latitude,
                "longitude": j.longitude,
                "speed_limit_kmph": j.speed_limit_kmph,
                "has_brts": j.has_brts,
                "has_metro_nearby": j.has_metro_nearby,
                "is_official_blackspot": j.is_official_blackspot,
                "waterlogging_prone": j.waterlogging_prone,
                "congestion_index": round(c, 1),
                "congestion_level": _congestion_label(c),
                "predicted_speed_kmph": round(s, 1),
                "accident_risk_score": round(r, 1),
                "accident_risk_level": _risk_label(r),
                "incident_probability_pct": round(p * 100.0, 1),
                "high_risk_alert": r >= 52.0 or p >= 0.35,
                "risk_factors": factors,
                "recommended_actions": actions,
            })

        high_risk = [r for r in results if r["accident_risk_level"] in ("High", "Critical")]
        severe_cong = [r for r in results if r["congestion_level"] in ("High", "Severe")]

        return {
            "summary": {
                "total_junctions": len(results),
                "city_avg_congestion": round(float(np.mean(congs)), 1),
                "city_avg_speed_kmph": round(float(np.mean(speeds)), 1),
                "city_avg_risk_score": round(float(np.mean(risks)), 1),
                "high_risk_junctions_count": len(high_risk),
                "high_congestion_junctions_count": len(severe_cong),
            },
            "junctions": sorted(results, key=lambda item: item["accident_risk_score"], reverse=True),
        }

    def forecast_24h(
        self,
        junction_id: str,
        day_of_week: int,
        month: int,
        weather_condition: str = "Clear",
        rainfall_mm: Optional[float] = None,
        is_festival_day: int = 0,
        is_stadium_event_day: int = 0,
        roadwork_active: int = 0,
    ) -> List[Dict[str, Any]]:
        if junction_id not in JUNCTION_BY_ID:
            raise ValueError(f"Unknown Ahmedabad junction_id: {junction_id}")
        junction = JUNCTION_BY_ID[junction_id]
        rows = [
            self._build_feature_row(
                junction=junction,
                hour=h,
                day_of_week=day_of_week,
                month=month,
                weather_condition=weather_condition,
                rainfall_mm=rainfall_mm,
                is_festival_day=is_festival_day,
                is_stadium_event_day=is_stadium_event_day,
                roadwork_active=roadwork_active,
            )
            for h in range(24)
        ]
        X_in = pd.DataFrame(rows)[self.features]
        congs = np.clip(self.cong_model.predict(X_in), 0.0, 100.0)
        speeds = np.clip(self.speed_model.predict(X_in), 5.0, 90.0)
        risks = np.clip(self.risk_model.predict(X_in), 0.0, 100.0)
        inc_probs = np.clip(self.incident_model.predict_proba(X_in)[:, 1], 0.0, 1.0)

        return [
            {
                "hour": h,
                "label": f"{h:02d}:00",
                "congestion_index": round(float(congs[h]), 1),
                "congestion_level": _congestion_label(float(congs[h])),
                "predicted_speed_kmph": round(float(speeds[h]), 1),
                "accident_risk_score": round(float(risks[h]), 1),
                "accident_risk_level": _risk_label(float(risks[h])),
                "incident_probability_pct": round(float(inc_probs[h] * 100.0), 1),
            }
            for h in range(24)
        ]
