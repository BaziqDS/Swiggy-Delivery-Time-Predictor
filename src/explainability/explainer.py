from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn import set_config
from sklearn.utils import check_random_state

set_config(transform_output="pandas")

logger = logging.getLogger("explainability")

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "age": "Rider Age",
    "ratings": "Rider Rating",
    "weather": "Weather Conditions",
    "traffic": "Road Traffic Density",
    "vehicle_condition": "Vehicle Condition",
    "type_of_order": "Order Type",
    "type_of_vehicle": "Vehicle Type",
    "multiple_deliveries": "Batched Deliveries",
    "festival": "Festival Day",
    "city_type": "City Area Type",
    "city_name": "City",
    "order_month": "Order Month",
    "order_day_of_week": "Day of Week",
    "is_weekend": "Weekend Indicator",
    "pickup_time_minutes": "Kitchen Prep & Pickup Time",
    "order_time_hour": "Order Hour",
    "order_time_of_day": "Time of Day",
    "distance": "Delivery Distance (km)",
}


@dataclass
class ShapResult:
    output_scale: str
    black_box_prediction: float
    expected_value: float
    reconstructed_output: float
    abs_reconstruction_error: float
    feature_attributions: dict[str, float]


@dataclass
class LimeResult:
    black_box_prediction: float
    local_surrogate_prediction: float
    local_fidelity_r2: float
    intercept: float
    feature_attributions: dict[str, float]
    feature_rules: dict[str, str]


@dataclass
class AgreementResult:
    shap_top3: list[str]
    lime_top3: list[str]
    shared_top3: list[str]
    top3_agreement: float
    same_direction_count: int
    directional_agreement: float | None


@dataclass
class CombinedExplanation:
    shap: ShapResult
    lime: LimeResult
    agreement: AgreementResult
    plain_language_summary: str
    limitations_note: str


def _encode_raw_df_for_lime(
    df: pd.DataFrame,
    raw_features: list[str],
    category_to_idx: dict[str, dict[str, int]],
) -> np.ndarray:
    """Encode the 18 raw input features into a numeric array for LimeTabularExplainer."""
    out = np.zeros((len(df), len(raw_features)), dtype=np.float64)
    for col_idx, col in enumerate(raw_features):
        if col in category_to_idx:
            mapping = category_to_idx[col]
            raw_vals = df[col].tolist()
            encoded_col = []
            for v in raw_vals:
                key = str(int(round(v))) if isinstance(v, (int, float, np.integer, np.floating)) and str(int(round(v))) in mapping else str(v)
                encoded_col.append(mapping.get(key, 0))
            out[:, col_idx] = encoded_col
        else:
            out[:, col_idx] = df[col].astype(float).to_numpy()
    return out


def _decode_lime_array_to_df(
    arr: np.ndarray,
    raw_features: list[str],
    categorical_names: dict[int, list[str]],
    int_columns: set[str],
) -> pd.DataFrame:
    """Decode perturbed LIME samples back into the exact 18-column raw DataFrame schema."""
    data: dict[str, Any] = {}
    for col_idx, col in enumerate(raw_features):
        col_vals = arr[:, col_idx]
        if col_idx in categorical_names:
            names = categorical_names[col_idx]
            max_i = len(names) - 1
            indices = np.clip(np.rint(col_vals).astype(int), 0, max_i)
            decoded = [names[i] for i in indices]
            if col in int_columns:
                data[col] = [int(v) for v in decoded]
            else:
                data[col] = decoded
        elif col in int_columns:
            data[col] = np.rint(col_vals).astype(int)
        else:
            data[col] = col_vals.astype(float)
    return pd.DataFrame(data, columns=raw_features)


def build_and_save_artifacts(root_dir: Path | None = None) -> dict[str, Path]:
    """Build and persist TreeSHAP and LIME artifacts from the trained model and training data."""
    root = root_dir or Path(__file__).resolve().parent.parent.parent
    models_dir = root / "models"
    train_raw_path = root / "data" / "interim" / "train.csv"

    model = joblib.load(models_dir / "model.joblib")
    with open(models_dir / "feature_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    raw_features: list[str] = metadata["raw_features"]
    target: str = metadata["target"]
    categorical_values: dict[str, list[str]] = metadata["categorical_values"]

    # 1. Exact TreeSHAP explainer for XGBoost (Ch. 20)
    shap_explainer = shap.TreeExplainer(model)
    shap_path = models_dir / "shap_explainer.joblib"
    joblib.dump(shap_explainer, shap_path, compress=3)

    # 2. LIME background artifact in the 18 original raw feature space (Ch. 19)
    train_df = pd.read_csv(train_raw_path).dropna().reset_index(drop=True)
    X_train_raw = train_df[raw_features]

    categorical_features: list[int] = []
    categorical_names: dict[int, list[str]] = {}
    category_to_idx: dict[str, dict[str, int]] = {}
    int_columns: set[str] = set()

    for idx, col in enumerate(raw_features):
        if col in categorical_values:
            cats = list(categorical_values[col])
            categorical_features.append(idx)
            categorical_names[idx] = cats
            category_to_idx[col] = {cat: i for i, cat in enumerate(cats)}
        elif col == "is_weekend":
            cats = ["0", "1"]
            categorical_features.append(idx)
            categorical_names[idx] = cats
            category_to_idx[col] = {"0": 0, "1": 1}
            int_columns.add(col)
        elif pd.api.types.is_integer_dtype(X_train_raw[col]):
            int_columns.add(col)

    encoded_train = _encode_raw_df_for_lime(X_train_raw, raw_features, category_to_idx).astype(np.float32)

    lime_artifacts = {
        "raw_features": raw_features,
        "training_data": encoded_train,
        "categorical_features": categorical_features,
        "categorical_names": categorical_names,
        "category_to_idx": category_to_idx,
        "int_columns": sorted(int_columns),
        "target_name": target,
    }
    lime_path = models_dir / "lime_artifacts.joblib"
    joblib.dump(lime_artifacts, lime_path, compress=3)

    return {
        "shap_explainer": shap_path,
        "lime_artifacts": lime_path,
    }


def _format_feature_value(feature: str, value: Any) -> str:
    if feature == "distance":
        return f"{float(value):.2f} km"
    if feature == "pickup_time_minutes":
        return f"{float(value):.0f} min"
    if feature == "order_time_hour":
        return f"{int(round(float(value))):02d}:00"
    if feature == "ratings":
        return f"{float(value):.1f}"
    if feature == "age":
        return f"{int(round(float(value)))} yrs"
    if feature == "is_weekend":
        return "Yes" if int(round(float(value))) == 1 else "No"
    if feature == "multiple_deliveries":
        return f"{int(round(float(value)))}"
    if feature == "vehicle_condition":
        labels = {0: "Poor (0)", 1: "Fair (1)", 2: "Good (2)"}
        return labels.get(int(round(float(value))), str(value))
    if isinstance(value, str):
        return value.replace("_", " ").title()
    return str(value)


class DeliveryExplainer:
    """Loads saved model, preprocessor, TreeSHAP, and LIME artifacts for local explanations."""

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = root_dir or Path(__file__).resolve().parent.parent.parent
        models_dir = self.root_dir / "models"

        self.preprocessor = joblib.load(models_dir / "preprocessor.joblib")
        self.preprocessor.set_output(transform="pandas")
        self.model = joblib.load(models_dir / "model.joblib")
        self.shap_explainer = joblib.load(models_dir / "shap_explainer.joblib")
        self.lime_artifacts: dict = joblib.load(models_dir / "lime_artifacts.joblib")

        with open(models_dir / "feature_metadata.json", "r", encoding="utf-8") as f:
            self.metadata: dict = json.load(f)

        self.raw_features: list[str] = self.metadata["raw_features"]
        self.transformed_features: list[str] = self.metadata["transformed_features"]
        self.transformed_to_raw: dict[str, str] = self.metadata["transformed_to_raw"]

        self._lime_training_data: np.ndarray = self.lime_artifacts["training_data"].astype(np.float64)
        self._lime_cat_features: list[int] = self.lime_artifacts["categorical_features"]
        self._lime_cat_names: dict[int, list[str]] = self.lime_artifacts["categorical_names"]
        self._lime_cat_to_idx: dict[str, dict[str, int]] = self.lime_artifacts["category_to_idx"]
        self._lime_int_cols: set[str] = set(self.lime_artifacts["int_columns"])

        # Initialize LimeTabularExplainer once so quartile discretization is cached across calls
        self._lime_explainer = LimeTabularExplainer(
            training_data=self._lime_training_data,
            feature_names=self.raw_features,
            categorical_features=self._lime_cat_features,
            categorical_names=self._lime_cat_names,
            mode="regression",
            discretize_continuous=True,
            random_state=42,
        )

    def _predict_from_lime_array(self, arr: np.ndarray) -> np.ndarray:
        raw_df = _decode_lime_array_to_df(
            arr,
            raw_features=self.raw_features,
            categorical_names=self._lime_cat_names,
            int_columns=self._lime_int_cols,
        )
        transformed = self.preprocessor.transform(raw_df)
        return self.model.predict(transformed).astype(np.float64)

    def explain_shap(self, raw_df: pd.DataFrame) -> ShapResult:
        row_df = raw_df[self.raw_features].iloc[[0]].copy()
        transformed_df = self.preprocessor.transform(row_df)
        pred = float(self.model.predict(transformed_df)[0])

        shap_vals_transformed = np.ravel(self.shap_explainer.shap_values(transformed_df))
        expected_val = float(np.ravel(self.shap_explainer.expected_value)[0])

        # Aggregate one-hot encoded SHAP values additively back to the 18 original input features
        raw_attributions: dict[str, float] = {f: 0.0 for f in self.raw_features}
        trans_cols = (
            list(transformed_df.columns)
            if hasattr(transformed_df, "columns")
            else self.transformed_features
        )
        for col_name, val in zip(trans_cols, shap_vals_transformed):
            orig_feat = self.transformed_to_raw.get(col_name, col_name)
            raw_attributions[orig_feat] = raw_attributions.get(orig_feat, 0.0) + float(val)

        reconstructed = expected_val + sum(raw_attributions.values())
        abs_error = abs(pred - reconstructed)

        return ShapResult(
            output_scale="Raw score (delivery time in minutes)",
            black_box_prediction=pred,
            expected_value=expected_val,
            reconstructed_output=reconstructed,
            abs_reconstruction_error=abs_error,
            feature_attributions=raw_attributions,
        )

    def explain_lime(
        self,
        raw_df: pd.DataFrame,
        num_samples: int = 2000,
        random_state: int = 42,
    ) -> LimeResult:
        row_df = raw_df[self.raw_features].iloc[[0]].copy()
        transformed_df = self.preprocessor.transform(row_df)
        pred = float(self.model.predict(transformed_df)[0])

        encoded_row = _encode_raw_df_for_lime(
            row_df,
            raw_features=self.raw_features,
            category_to_idx=self._lime_cat_to_idx,
        )[0]

        rng = check_random_state(random_state)
        self._lime_explainer.random_state = rng
        self._lime_explainer.base.random_state = rng
        if self._lime_explainer.discretizer is not None:
            self._lime_explainer.discretizer.random_state = rng

        exp = self._lime_explainer.explain_instance(
            data_row=encoded_row,
            predict_fn=self._predict_from_lime_array,
            num_features=len(self.raw_features),
            num_samples=num_samples,
        )

        raw_attributions: dict[str, float] = {f: 0.0 for f in self.raw_features}
        feature_rules: dict[str, str] = {}

        local_pairs = exp.local_exp.get(1, [])
        as_list_pairs = exp.as_list()
        for (feat_idx, weight), (rule_str, _) in zip(local_pairs, as_list_pairs):
            feat_name = self.raw_features[int(feat_idx)]
            raw_attributions[feat_name] = float(weight)
            feature_rules[feat_name] = str(rule_str)

        local_pred = float(np.ravel(exp.local_pred)[0])
        fidelity_r2 = float(exp.score)
        intercept_val = float(exp.intercept[1]) if isinstance(exp.intercept, dict) else float(exp.intercept)

        return LimeResult(
            black_box_prediction=pred,
            local_surrogate_prediction=local_pred,
            local_fidelity_r2=fidelity_r2,
            intercept=intercept_val,
            feature_attributions=raw_attributions,
            feature_rules=feature_rules,
        )

    @staticmethod
    def compute_agreement(shap_res: ShapResult, lime_res: LimeResult) -> AgreementResult:
        shap_ranked = sorted(
            shap_res.feature_attributions.items(),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )
        lime_ranked = sorted(
            lime_res.feature_attributions.items(),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )

        shap_top3 = [feat for feat, _ in shap_ranked[:3]]
        lime_top3 = [feat for feat, _ in lime_ranked[:3]]
        shared_top3 = [feat for feat in shap_top3 if feat in lime_top3]
        top3_agreement = len(shared_top3) / 3.0

        same_dir = 0
        for feat in shared_top3:
            s_val = shap_res.feature_attributions[feat]
            l_val = lime_res.feature_attributions[feat]
            if (s_val >= 0 and l_val >= 0) or (s_val < 0 and l_val < 0):
                same_dir += 1

        directional_agreement = (same_dir / len(shared_top3)) if shared_top3 else None

        return AgreementResult(
            shap_top3=shap_top3,
            lime_top3=lime_top3,
            shared_top3=shared_top3,
            top3_agreement=top3_agreement,
            same_direction_count=same_dir,
            directional_agreement=directional_agreement,
        )

    @staticmethod
    def generate_plain_language(
        raw_df: pd.DataFrame,
        shap_res: ShapResult,
        lime_res: LimeResult,
        agreement: AgreementResult,
    ) -> tuple[str, str]:
        row = raw_df.iloc[0]
        pred = shap_res.black_box_prediction
        base = shap_res.expected_value
        diff = pred - base

        if abs(diff) < 0.5:
            comparison = f"right in line with the typical average delivery time of {base:.1f} minutes"
        elif diff > 0:
            comparison = f"{diff:.1f} minutes slower than the typical average of {base:.1f} minutes"
        else:
            comparison = f"{abs(diff):.1f} minutes faster than the typical average of {base:.1f} minutes"

        top_drivers = sorted(
            shap_res.feature_attributions.items(),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )[:3]

        driver_phrases: list[str] = []
        for feat, val in top_drivers:
            label = FEATURE_DISPLAY_NAMES.get(feat, feat)
            formatted_val = _format_feature_value(feat, row[feat])
            if abs(val) < 1e-6:
                driver_phrases.append(f"{label} ({formatted_val}) had negligible effect on the estimate")
            else:
                direction = "increased" if val > 0 else "reduced"
                driver_phrases.append(
                    f"{label} ({formatted_val}) {direction} the estimate by {abs(val):.1f} min"
                )

        shared_count = len(agreement.shared_top3)
        if shared_count == 3:
            agree_text = "Both SHAP and LIME identified the exact same top 3 factors."
        elif shared_count > 0:
            shared_names = ", ".join(FEATURE_DISPLAY_NAMES.get(f, f) for f in agreement.shared_top3)
            agree_text = f"SHAP and LIME agreed on {shared_count} of the top 3 factors ({shared_names})."
        else:
            agree_text = "SHAP and LIME ranked different top 3 factors for this specific order, so interpret the ranking with extra caution."

        summary = (
            f"The model predicts a delivery time of {pred:.1f} minutes, which is {comparison}. "
            f"The main drivers for this order were: {'; '.join(driver_phrases)}. "
            f"{agree_text}"
        )

        limitations = (
            "Limitations: These explanations describe how the trained XGBoost model reached its prediction, "
            "not real-world cause and effect. LIME fits a local linear approximation using random perturbations "
            f"(local weighted R2 = {lime_res.local_fidelity_r2:.2f} for this order), so its rankings can shift slightly "
            "across random seeds or kernel widths when the model behaves non-linearly. TreeSHAP computes exact "
            "Shapley contributions for the tree ensemble, but perturbing correlated inputs (such as traffic, "
            "order hour, and time of day) treats features independently."
        )

        return summary, limitations

    def explain(
        self,
        raw_df: pd.DataFrame,
        num_samples: int = 2000,
        random_state: int = 42,
    ) -> CombinedExplanation:
        shap_res = self.explain_shap(raw_df)
        lime_res = self.explain_lime(raw_df, num_samples=num_samples, random_state=random_state)
        agreement = self.compute_agreement(shap_res, lime_res)
        summary, limitations = self.generate_plain_language(raw_df, shap_res, lime_res, agreement)

        return CombinedExplanation(
            shap=shap_res,
            lime=lime_res,
            agreement=agreement,
            plain_language_summary=summary,
            limitations_note=limitations,
        )
