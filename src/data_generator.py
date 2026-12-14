"""Synthetic-yet-grounded Ahmedabad traffic telemetry and accident risk dataset generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from .config import AHMEDABAD_JUNCTIONS, get_junctions_dicts

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATASET_PATH = DATA_DIR / "ahmedabad_traffic_data.csv"
JUNCTIONS_PATH = DATA_DIR / "ahmedabad_junctions.json"


def _hourly_demand_multiplier(hour: int, is_weekend: int, road_type: str, temp_c: float) -> float:
    """Models Ahmedabad's characteristic late-morning & heavy 6-9 PM evening traffic curve."""
    # Base diurnal profile (0..23)
    weekday_curve = np.array([
        0.16, 0.12, 0.10, 0.10, 0.14, 0.24,  # 00-05
        0.40, 0.62, 0.85, 1.02, 1.06, 0.94,  # 06-11 (office/school peak 9-11)
        0.80, 0.72, 0.68, 0.74, 0.86, 1.04,  # 12-17 (afternoon dip, 4-5pm ramp)
        1.22, 1.28, 1.16, 0.88, 0.56, 0.30,  # 18-23 (Ahmedabad intense 6-8:30 PM rush)
    ])
    weekend_curve = np.array([
        0.22, 0.16, 0.12, 0.10, 0.12, 0.18,
        0.26, 0.38, 0.52, 0.65, 0.76, 0.84,
        0.82, 0.78, 0.74, 0.78, 0.88, 1.00,
        1.14, 1.22, 1.18, 0.98, 0.72, 0.42,
    ])
    base = weekend_curve[hour] if is_weekend else weekday_curve[hour]

    # S.G. Highway is significantly busier on weekdays than weekends; Walled City stays busy on weekends
    if is_weekend and road_type == "Highway":
        base *= 0.82
    elif is_weekend and road_type == "Walled City / Transit Hub":
        base *= 1.08

    # Ahmedabad scorching summer afternoons (13:00-16:30 above 40C) reduce two-wheeler midday trips & push evening rebound
    if temp_c >= 40.0 and 13 <= hour <= 16:
        base *= 0.86
    elif temp_c >= 40.0 and 19 <= hour <= 22:
        base *= 1.07

    return float(base)


def _weather_for_month(rng: np.random.Generator, month: int, hour: int) -> Tuple[str, float, float, float]:
    """Generate realistic Ahmedabad weather: condition, rainfall_mm, temperature_c, visibility_km."""
    # Diurnal temperature baseline by month in Ahmedabad
    monthly_mean_temp = {
        1: 21.0, 2: 24.0, 3: 29.0, 4: 34.0, 5: 37.5, 6: 35.0,
        7: 30.5, 8: 29.5, 9: 30.5, 10: 29.5, 11: 25.5, 12: 22.0,
    }[month]
    diurnal_offset = -5.5 * np.cos((hour - 15) * np.pi / 12.0)
    temp_c = float(np.clip(monthly_mean_temp + diurnal_offset + rng.normal(0, 1.6), 11.0, 46.5))

    # Monsoon months: Jun-Sep
    if month in (7, 8):
        p_clear, p_cloudy, p_light, p_heavy, p_fog = 0.34, 0.28, 0.24, 0.14, 0.00
    elif month in (6, 9):
        p_clear, p_cloudy, p_light, p_heavy, p_fog = 0.52, 0.24, 0.16, 0.08, 0.00
    elif month in (12, 1) and (hour <= 7 or hour >= 22):
        p_clear, p_cloudy, p_light, p_heavy, p_fog = 0.68, 0.12, 0.02, 0.00, 0.18
    else:
        p_clear, p_cloudy, p_light, p_heavy, p_fog = 0.84, 0.13, 0.02, 0.00, 0.01

    probs = np.array([p_clear, p_cloudy, p_light, p_heavy, p_fog])
    probs = probs / probs.sum()
    condition = rng.choice(["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog/Haze"], p=probs)

    if condition == "Heavy Rain":
        rainfall_mm = float(np.clip(rng.gamma(3.2, 8.5) + 12.0, 15.0, 95.0))
        visibility_km = float(np.clip(rng.normal(2.4, 0.6), 0.7, 4.5))
    elif condition == "Light Rain":
        rainfall_mm = float(np.clip(rng.gamma(1.8, 3.0) + 1.5, 1.5, 14.9))
        visibility_km = float(np.clip(rng.normal(5.2, 1.0), 2.5, 8.0))
    elif condition == "Fog/Haze":
        rainfall_mm = 0.0
        visibility_km = float(np.clip(rng.normal(1.6, 0.5), 0.4, 3.2))
    elif condition == "Cloudy":
        rainfall_mm = 0.0
        visibility_km = float(np.clip(rng.normal(7.8, 1.1), 4.5, 10.0))
    else:
        rainfall_mm = 0.0
        visibility_km = float(np.clip(rng.normal(9.4, 0.6), 6.5, 10.0))

    return condition, round(rainfall_mm, 1), round(temp_c, 1), round(visibility_km, 2)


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


def generate_ahmedabad_dataset(
    n_days: int = 90,
    seed: int = 42,
    save: bool = True,
) -> pd.DataFrame:
    """Generate realistic hourly traffic & accident risk records across 17 Ahmedabad junctions."""
    rng = np.random.default_rng(seed)

    # Span 90 days across winter, summer, and monsoon windows so all seasonal patterns are learned
    date_blocks = [
        pd.date_range("2025-07-01", periods=n_days // 3, freq="D"),  # Peak Monsoon
        pd.date_range("2025-10-15", periods=n_days // 3, freq="D"),  # Navratri / Diwali / Post-monsoon
        pd.date_range("2026-01-10", periods=n_days - 2 * (n_days // 3), freq="D"),  # Uttarayan / Winter-Spring
    ]
    all_dates = date_blocks[0].append(date_blocks[1]).append(date_blocks[2])

    records = []
    for day in all_dates:
        month = int(day.month)
        dow = int(day.dayofweek)
        is_weekend = int(dow >= 5)
        # Ahmedabad festival / major event calendar markers
        is_festival_day = int(
            (month == 1 and day.day in (14, 15))  # Uttarayan
            or (month == 10 and 15 <= day.day <= 24)  # Navratri / Dussehra window
            or (month == 11 and 1 <= day.day <= 5)  # Diwali / Gujarati New Year
        )
        is_stadium_event_day = int((dow in (5, 6) and rng.random() < 0.18) or rng.random() < 0.04)

        for hour in range(24):
            weather_cond, rainfall_mm, temp_c, visibility_km = _weather_for_month(rng, month, hour)

            for j in AHMEDABAD_JUNCTIONS:
                demand_mult = _hourly_demand_multiplier(hour, is_weekend, j.road_type, temp_c)

                # Festival / Stadium event impacts
                event_mult = 1.0
                if is_festival_day and 17 <= hour <= 23:
                    event_mult += 0.24 if j.road_type in ("Highway", "Arterial") else 0.16
                if is_stadium_event_day and j.junction_id == "AMD-SPR-05" and 14 <= hour <= 23:
                    event_mult += 0.45

                # Occasional roadwork / metro-feeder lane reduction (~4% of junction-hours)
                roadwork_active = int(rng.random() < (0.06 if j.has_metro_nearby else 0.03))
                # Signal malfunction / manual traffic policing (~2.5%)
                signal_fault = int(rng.random() < 0.025)

                # Weather impact on capacity & volume
                rain_vol_drag = 1.0 - min(0.18, rainfall_mm * 0.0028)
                noise = rng.normal(1.0, 0.09)
                effective_flow = j.base_aadt * demand_mult * event_mult * rain_vol_drag * noise
                vehicle_count = int(np.clip(effective_flow, 120, 7200))

                # Heavy vehicle share spikes sharply at night (no-entry restrictions lift after 22:00/23:00 in Ahmedabad)
                if hour >= 22 or hour <= 5:
                    heavy_share = np.clip(j.heavy_vehicle_share * 1.85 + rng.normal(0, 0.03), 0.04, 0.68)
                else:
                    heavy_share = np.clip(j.heavy_vehicle_share * 0.72 + rng.normal(0, 0.02), 0.03, 0.42)

                two_wheeler_share = np.clip(
                    j.two_wheeler_share * (0.72 if rainfall_mm > 15 else 1.0) + rng.normal(0, 0.03),
                    0.18,
                    0.72,
                )

                # Effective capacity drops with rain, waterlogging, roadwork, signal fault, BRTS friction
                capacity_per_lane = 950.0 if j.road_type in ("Highway", "Ring Road") else 780.0
                base_capacity = j.lanes * capacity_per_lane
                effective_capacity = base_capacity
                if j.waterlogging_prone and rainfall_mm >= 15.0:
                    waterlogging_severity = min(0.42, 0.16 + (rainfall_mm - 15.0) * 0.005)
                    effective_capacity *= (1.0 - waterlogging_severity)
                elif rainfall_mm > 2.0:
                    effective_capacity *= (1.0 - min(0.18, rainfall_mm * 0.003))

                if roadwork_active:
                    effective_capacity *= 0.74
                if signal_fault:
                    effective_capacity *= 0.78
                if j.has_brts and 8 <= hour <= 21:
                    effective_capacity *= 0.94  # Curbside mixed-lane friction at BRTS crossings

                v_c_ratio = vehicle_count / max(effective_capacity, 400.0)

                # Congestion index (0 - 100) using BPR-inspired non-linear saturation curve
                raw_congestion = 100.0 * (1.0 - np.exp(-1.22 * (v_c_ratio ** 1.45)))
                raw_congestion += (6.5 if j.road_type == "Walled City / Transit Hub" and 10 <= hour <= 21 else 0.0)
                raw_congestion += (5.0 if signal_fault else 0.0)
                congestion_index = float(np.clip(raw_congestion + rng.normal(0, 3.0), 4.0, 99.5))

                # Average speed (km/h) inversely linked to congestion & rain/visibility
                free_flow_speed = float(j.speed_limit_kmph) * (1.08 if (hour >= 22 or hour <= 5) else 0.98)
                speed_drop_factor = (1.0 - 0.76 * (congestion_index / 100.0) ** 1.15)
                weather_speed_factor = 1.0 - min(0.32, rainfall_mm * 0.0045) - (0.14 if visibility_km < 2.0 else 0.0)
                avg_speed_kmph = float(
                    np.clip(free_flow_speed * speed_drop_factor * weather_speed_factor + rng.normal(0, 2.2), 7.5, 84.0)
                )

                # Speed variance / reckless speeding differential (key Ahmedabad crash driver on SG Hwy & SP Ring Rd)
                speed_ratio = avg_speed_kmph / float(j.speed_limit_kmph)
                is_night = int(hour >= 22 or hour <= 5)

                # Accident risk index (0 - 100): models real Ahmedabad crash drivers:
                # 1. Official blackspot geometry & service-road merge conflict
                # 2. High speed + heavy vehicle share (night freight / SG Hwy speeding)
                # 3. Wet road / heavy monsoon rain / waterlogging / low visibility fog
                # 4. Vulnerable road users (pedestrian density + two-wheeler share)
                # 5. Stop-and-go congestion conflicts + signal faults + roadwork
                risk = 4.0
                risk += 16.0 if j.is_official_blackspot else 1.5
                risk += 16.0 * max(0.0, speed_ratio - 0.68)  # High-speed exposure
                risk += 28.0 * heavy_share
                risk += 10.0 * j.pedestrian_density_index * (0.55 if is_night else 1.0)
                risk += 7.5 * two_wheeler_share
                risk += 22.0 * (1.0 - j.lighting_quality) if is_night else 1.0
                risk += min(24.0, rainfall_mm * 0.42)
                risk += 9.5 if (j.waterlogging_prone and rainfall_mm >= 15.0) else 0.0
                risk += max(0.0, (4.0 - visibility_km) * 4.5)
                risk += 11.0 if signal_fault else 0.0
                risk += 8.0 if roadwork_active else 0.0
                risk += 0.16 * congestion_index  # Rear-end / lane-cutting conflicts in heavy congestion
                risk += 5.5 if (is_festival_day and hour >= 20) else 0.0
                # Interaction: night + poor lighting + heavy trucks on Ring Road / Highway
                if is_night and j.road_type in ("Highway", "Ring Road") and heavy_share > 0.25:
                    risk += 11.0

                accident_risk_score = float(np.clip(risk + rng.normal(0, 3.0), 4.0, 99.0))

                # Calibrated binary incident indicator (severe/reported crash or near-miss dispatch)
                incident_prob = 1.0 / (1.0 + np.exp(-(accident_risk_score - 66.0) / 8.5))
                incident_occurred = int(rng.random() < incident_prob)

                records.append({
                    "timestamp": day.strftime("%Y-%m-%d") + f" {hour:02d}:00:00",
                    "date": day.strftime("%Y-%m-%d"),
                    "month": month,
                    "hour": hour,
                    "day_of_week": dow,
                    "is_weekend": is_weekend,
                    "is_night": is_night,
                    "is_festival_day": is_festival_day,
                    "is_stadium_event_day": is_stadium_event_day,
                    "junction_id": j.junction_id,
                    "junction_name": j.name,
                    "corridor": j.corridor,
                    "zone": j.zone,
                    "road_type": j.road_type,
                    "latitude": j.latitude,
                    "longitude": j.longitude,
                    "lanes": j.lanes,
                    "speed_limit_kmph": j.speed_limit_kmph,
                    "has_brts": int(j.has_brts),
                    "has_metro_nearby": int(j.has_metro_nearby),
                    "is_official_blackspot": int(j.is_official_blackspot),
                    "waterlogging_prone": int(j.waterlogging_prone),
                    "lighting_quality": j.lighting_quality,
                    "pedestrian_density_index": j.pedestrian_density_index,
                    "weather_condition": weather_cond,
                    "rainfall_mm": rainfall_mm,
                    "temperature_c": temp_c,
                    "visibility_km": visibility_km,
                    "roadwork_active": roadwork_active,
                    "signal_fault": signal_fault,
                    "vehicle_count": vehicle_count,
                    "heavy_vehicle_share": round(float(heavy_share), 3),
                    "two_wheeler_share": round(float(two_wheeler_share), 3),
                    "avg_speed_kmph": round(avg_speed_kmph, 1),
                    "congestion_index": round(congestion_index, 1),
                    "congestion_level": _congestion_label(congestion_index),
                    "accident_risk_score": round(accident_risk_score, 1),
                    "accident_risk_level": _risk_label(accident_risk_score),
                    "incident_occurred": incident_occurred,
                })

    df = pd.DataFrame(records)
    if save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(DATASET_PATH, index=False)
        with open(JUNCTIONS_PATH, "w", encoding="utf-8") as f:
            json.dump(get_junctions_dicts(), f, indent=2)
    return df


if __name__ == "__main__":
    df = generate_ahmedabad_dataset()
    print(f"Generated {len(df):,} rows across {df['junction_id'].nunique()} Ahmedabad junctions.")
    print("Congestion level counts:\n", df["congestion_level"].value_counts())
    print("Accident risk level counts:\n", df["accident_risk_level"].value_counts())
