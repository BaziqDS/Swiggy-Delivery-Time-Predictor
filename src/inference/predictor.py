from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path

import joblib
import pandas as pd
from sklearn import set_config

set_config(transform_output="pandas")


@dataclass
class PredictionResult:
    predicted_minutes: float
    distance_km: float
    eta_low_min: float
    eta_high_min: float
    warnings: list[str]
    raw_features_df: pd.DataFrame
    transformed_features_df: pd.DataFrame


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers matching src/data/data_cleaning.py."""
    r_lat1, r_lon1, r_lat2, r_lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = r_lat2 - r_lat1
    dlon = r_lon2 - r_lon1
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(r_lat1) * math.cos(r_lat2) * math.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * math.asin(min(1.0, math.sqrt(a)))
    return 6371.0 * c


def derive_time_of_day(hour: int) -> str:
    """Map hour (0 to 23) using the exact bin edges from src/data/data_cleaning.py."""
    if hour <= 6:
        return "after_midnight"
    if hour <= 12:
        return "morning"
    if hour <= 17:
        return "afternoon"
    if hour <= 20:
        return "evening"
    return "night"


class DeliveryTimePredictor:
    """Standalone inference wrapper around the saved preprocessor and tuned XGBoost model."""

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = root_dir or Path(__file__).resolve().parent.parent.parent
        models_dir = self.root_dir / "models"
        reports_dir = self.root_dir / "reports"

        self.preprocessor = joblib.load(models_dir / "preprocessor.joblib")
        self.preprocessor.set_output(transform="pandas")
        self.model = joblib.load(models_dir / "model.joblib")

        with open(models_dir / "feature_metadata.json", "r", encoding="utf-8") as f:
            self.metadata: dict = json.load(f)

        metrics_path = reports_dir / "test_metrics.json"
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                self.test_metrics: dict = json.load(f)
        else:
            self.test_metrics = {}

        self.selected_model_name: str = self.metadata.get("selected_model", "XGBoost")
        self.raw_features: list[str] = self.metadata["raw_features"]

        selected_key = self.test_metrics.get("selected_model", "Tuned XGBoost")
        selected_eval = self.test_metrics.get("models", {}).get(selected_key, {}).get("test", {})
        self.test_mae: float = float(selected_eval.get("mae", 3.05))
        self.test_rmse: float = float(selected_eval.get("rmse", 3.79))
        self.test_r2: float = float(selected_eval.get("r2", 0.8366))

    MAX_ALLOWED_DISTANCE_KM = 25.0
    ALLOWED_PICKUP_MINUTES = {5.0, 10.0, 15.0}

    def build_feature_row(
        self,
        *,
        age: float,
        ratings: float,
        weather: str,
        traffic: str,
        vehicle_condition: int,
        type_of_order: str,
        type_of_vehicle: str,
        multiple_deliveries: int,
        festival: str,
        city_type: str,
        city_name: str,
        order_date: date,
        order_time: time,
        pickup_time_minutes: float,
        restaurant_lat: float,
        restaurant_lon: float,
        delivery_lat: float,
        delivery_lon: float,
    ) -> tuple[pd.DataFrame, float, list[str]]:
        distance_km = haversine_km(restaurant_lat, restaurant_lon, delivery_lat, delivery_lon)
        day_name = order_date.strftime("%A").lower()
        is_weekend = 1 if day_name in {"saturday", "sunday"} else 0
        order_hour = float(order_time.hour)
        order_tod = derive_time_of_day(order_time.hour)

        row = {
            "age": float(age),
            "ratings": float(ratings),
            "weather": weather.strip().lower(),
            "traffic": traffic.strip().lower(),
            "vehicle_condition": int(vehicle_condition),
            "type_of_order": type_of_order.strip().lower(),
            "type_of_vehicle": type_of_vehicle.strip().lower(),
            "multiple_deliveries": float(multiple_deliveries),
            "festival": festival.strip().lower(),
            "city_type": city_type.strip().lower(),
            "city_name": city_name.strip().upper(),
            "order_month": int(order_date.month),
            "order_day_of_week": day_name,
            "is_weekend": int(is_weekend),
            "pickup_time_minutes": float(pickup_time_minutes),
            "order_time_hour": order_hour,
            "order_time_of_day": order_tod,
            "distance": float(distance_km),
        }

        # Server-side categorical validation against exact training categories
        allowed_cats: dict[str, list[str]] = self.metadata.get("categorical_values", {})
        for col, valid_values in allowed_cats.items():
            if row[col] not in valid_values:
                raise ValueError(
                    f"Invalid value '{row[col]}' for '{col}'. Allowed values: {', '.join(valid_values)}."
                )

        # Hard range checks on numeric fields
        if not (20.0 <= row["age"] <= 39.0):
            raise ValueError(f"Rider age must be between 20 and 39 (got {row['age']}).")
        if not (2.5 <= row["ratings"] <= 5.0):
            raise ValueError(f"Rider rating must be between 2.5 and 5.0 (got {row['ratings']}).")
        if row["vehicle_condition"] not in (0, 1, 2):
            raise ValueError(f"Vehicle condition must be 0, 1, or 2 (got {row['vehicle_condition']}).")
        if not (0.0 <= row["multiple_deliveries"] <= 3.0):
            raise ValueError(
                f"Multiple deliveries must be between 0 and 3 (got {row['multiple_deliveries']})."
            )
        if not (5.0 <= row["pickup_time_minutes"] <= 15.0):
            raise ValueError(
                f"Pickup time must be between 5 and 15 minutes (got {row['pickup_time_minutes']})."
            )
        if distance_km > self.MAX_ALLOWED_DISTANCE_KM:
            raise ValueError(
                f"Selected drop-off is {distance_km:.2f} km away, which exceeds the maximum "
                f"supported delivery radius of {self.MAX_ALLOWED_DISTANCE_KM:.0f} km. "
                "Please choose a closer drop-off point on the map."
            )

        warnings: list[str] = []
        dist_bounds = self.metadata.get("numeric_ranges", {}).get("distance", {})
        min_d = float(dist_bounds.get("min", 1.47))
        max_d = float(dist_bounds.get("max", 20.97))
        if distance_km < min_d:
            warnings.append(
                f"Selected drop-off is {distance_km:.2f} km away, below the training minimum "
                f"({min_d:.2f} km to {max_d:.2f} km)."
            )
        elif distance_km > max_d:
            warnings.append(
                f"Selected drop-off is {distance_km:.2f} km away, above the training maximum "
                f"({min_d:.2f} km to {max_d:.2f} km). Predictions near the outer radius may be less reliable."
            )

        month_bounds = self.metadata.get("numeric_ranges", {}).get("order_month", {})
        min_m = int(month_bounds.get("min", 2))
        max_m = int(month_bounds.get("max", 4))
        if not (min_m <= row["order_month"] <= max_m):
            warnings.append(
                f"Order month ({row['order_month']}) is outside the training data collection window "
                f"(months {min_m} to {max_m}, February through April)."
            )

        if row["pickup_time_minutes"] not in self.ALLOWED_PICKUP_MINUTES:
            warnings.append(
                f"Pickup time ({row['pickup_time_minutes']:.0f} min) falls between the discrete values "
                "observed in training (5, 10, and 15 minutes)."
            )

        raw_df = pd.DataFrame([row])[self.raw_features]
        return raw_df, distance_km, warnings

    def predict(self, **kwargs) -> PredictionResult:
        raw_df, distance_km, warnings = self.build_feature_row(**kwargs)
        transformed_df = self.preprocessor.transform(raw_df)
        pred_raw = float(self.model.predict(transformed_df)[0])

        eta_low = max(1.0, pred_raw - self.test_mae)
        eta_high = pred_raw + self.test_mae

        return PredictionResult(
            predicted_minutes=pred_raw,
            distance_km=distance_km,
            eta_low_min=eta_low,
            eta_high_min=eta_high,
            warnings=warnings,
            raw_features_df=raw_df,
            transformed_features_df=transformed_df,
        )
