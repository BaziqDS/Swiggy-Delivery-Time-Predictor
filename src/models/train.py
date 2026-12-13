import json
import logging
from pathlib import Path

import joblib
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

TARGET = "time_taken"

logger = logging.getLogger("model_training")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
logger.addHandler(handler)


def load_data(data_path: Path) -> pd.DataFrame:
    return pd.read_csv(data_path)


def read_params(file_path: Path) -> dict:
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_feature_metadata(
    raw_train_df: pd.DataFrame,
    trans_columns: list[str],
    selected_model: str,
) -> dict:
    raw_features = [c for c in raw_train_df.columns if c != TARGET]
    numeric_ranges = {}
    categorical_values = {}

    for col in raw_features:
        if pd.api.types.is_numeric_dtype(raw_train_df[col]):
            numeric_ranges[col] = {
                "min": float(raw_train_df[col].min()),
                "max": float(raw_train_df[col].max()),
                "median": float(raw_train_df[col].median()),
            }
        else:
            categorical_values[col] = sorted(raw_train_df[col].dropna().astype(str).unique().tolist())

    # Map each transformed feature back to its original raw input feature
    transformed_to_raw = {}
    for tc in trans_columns:
        if tc in raw_features:
            transformed_to_raw[tc] = tc
        else:
            matched = None
            for rf in sorted(raw_features, key=len, reverse=True):
                if tc.startswith(f"{rf}_"):
                    matched = rf
                    break
            transformed_to_raw[tc] = matched if matched is not None else tc

    return {
        "target": TARGET,
        "selected_model": selected_model,
        "num_raw_features": len(raw_features),
        "raw_features": raw_features,
        "num_transformed_features": len(trans_columns),
        "transformed_features": trans_columns,
        "transformed_to_raw": transformed_to_raw,
        "numeric_ranges": numeric_ranges,
        "categorical_values": categorical_values,
    }


if __name__ == "__main__":
    root_path = Path(__file__).parent.parent.parent
    train_trans_path = root_path / "data" / "processed" / "train_trans.csv"
    train_raw_path = root_path / "data" / "interim" / "train.csv"
    params_path = root_path / "params.yaml"
    model_save_dir = root_path / "models"
    model_save_dir.mkdir(exist_ok=True, parents=True)

    train_df = load_data(train_trans_path)
    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]
    logger.info(f"Loaded transformed training data: {X_train.shape[0]} rows, {X_train.shape[1]} columns")

    params_cfg = read_params(params_path)["Train"]
    selected_model = params_cfg["Selected_Model"]
    model_params = params_cfg[selected_model]
    logger.info(f"Training selected model: {selected_model}")

    if selected_model == "XGBoost":
        model = XGBRegressor(**model_params)
    elif selected_model == "LightGBM":
        model = LGBMRegressor(**model_params)
    else:
        raise ValueError(f"Unsupported Selected_Model: {selected_model}")

    model.fit(X_train, y_train)
    joblib.dump(model, model_save_dir / "model.joblib")
    logger.info(f"Saved trained {selected_model} model to {model_save_dir / 'model.joblib'}")

    # Save interpretable linear baseline for held-out test comparison
    baseline_lr = LinearRegression()
    baseline_lr.fit(X_train, y_train)
    joblib.dump(baseline_lr, model_save_dir / "baseline_linear.joblib")
    logger.info("Saved LinearRegression baseline model")

    # Save feature schema and mapping metadata for inference and explainability
    raw_train_df = load_data(train_raw_path).dropna().reset_index(drop=True)
    metadata = build_feature_metadata(
        raw_train_df=raw_train_df,
        trans_columns=X_train.columns.tolist(),
        selected_model=selected_model,
    )
    metadata_path = model_save_dir / "feature_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Saved feature metadata ({metadata['num_raw_features']} raw features) to {metadata_path}")
