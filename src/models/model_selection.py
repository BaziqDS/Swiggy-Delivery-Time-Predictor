import json
import logging
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import yaml
from lightgbm import LGBMRegressor
from sklearn import set_config
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

set_config(transform_output="pandas")
optuna.logging.set_verbosity(optuna.logging.WARNING)

TARGET = "time_taken"

NUM_COLS = [
    "age",
    "ratings",
    "pickup_time_minutes",
    "distance",
    "order_time_hour",
    "order_month",
]

NOMINAL_CAT_COLS = [
    "weather",
    "type_of_order",
    "type_of_vehicle",
    "festival",
    "city_type",
    "is_weekend",
    "order_time_of_day",
    "city_name",
    "order_day_of_week",
]

ORDINAL_CAT_COLS = ["traffic"]
TRAFFIC_ORDER = ["low", "medium", "high", "jam"]

logger = logging.getLogger("model_selection")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
logger.addHandler(handler)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("scale", MinMaxScaler(), NUM_COLS),
            (
                "nominal_encode",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                NOMINAL_CAT_COLS,
            ),
            (
                "ordinal_encode",
                OrdinalEncoder(
                    categories=[TRAFFIC_ORDER],
                    encoded_missing_value=-999,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ORDINAL_CAT_COLS,
            ),
        ],
        remainder="passthrough",
        n_jobs=-1,
        verbose_feature_names_out=False,
    )


def evaluate_cv(model, X: pd.DataFrame, y: pd.Series, cv: KFold) -> dict:
    pipe = Pipeline([("preprocess", build_preprocessor()), ("model", model)])
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    res = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    return {
        "cv_mae_mean": float(-res["test_mae"].mean()),
        "cv_mae_std": float(res["test_mae"].std()),
        "cv_rmse_mean": float(-res["test_rmse"].mean()),
        "cv_rmse_std": float(res["test_rmse"].std()),
        "cv_r2_mean": float(res["test_r2"].mean()),
        "cv_r2_std": float(res["test_r2"].std()),
    }


def tune_lgbm(X: pd.DataFrame, y: pd.Series, cv: KFold, n_trials: int = 25) -> dict:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 4, 20),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.25, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        metrics = evaluate_cv(LGBMRegressor(**params), X, y, cv)
        return metrics["cv_mae_mean"]

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        study_name="lgbm_cv_tuning",
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = dict(study.best_params)
    best_params.update({"random_state": 42, "n_jobs": -1, "verbose": -1})
    best_metrics = evaluate_cv(LGBMRegressor(**best_params), X, y, cv)
    return {
        "n_trials": n_trials,
        "best_params": best_params,
        "cv_metrics": best_metrics,
    }


def tune_xgb(X: pd.DataFrame, y: pd.Series, cv: KFold, n_trials: int = 25) -> dict:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.25, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
            "tree_method": "hist",
            "random_state": 42,
            "n_jobs": -1,
        }
        metrics = evaluate_cv(XGBRegressor(**params), X, y, cv)
        return metrics["cv_mae_mean"]

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        study_name="xgb_cv_tuning",
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = dict(study.best_params)
    best_params.update({"tree_method": "hist", "random_state": 42, "n_jobs": -1})
    best_metrics = evaluate_cv(XGBRegressor(**best_params), X, y, cv)
    return {
        "n_trials": n_trials,
        "best_params": best_params,
        "cv_metrics": best_metrics,
    }


if __name__ == "__main__":
    root_path = Path(__file__).parent.parent.parent
    train_path = root_path / "data" / "interim" / "train.csv"
    reports_dir = root_path / "reports"
    reports_dir.mkdir(exist_ok=True, parents=True)
    params_path = root_path / "params.yaml"

    df = pd.read_csv(train_path).dropna().reset_index(drop=True)
    X_train = df.drop(columns=[TARGET])
    y_train = df[TARGET]
    logger.info(f"Loaded training data: {X_train.shape[0]} rows, {X_train.shape[1]} features")

    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    candidates = [
        ("LinearRegression", "Interpretable Baseline", LinearRegression()),
        (
            "DecisionTreeRegressor",
            "Interpretable Baseline",
            DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=42),
        ),
        (
            "RandomForestRegressor",
            "Black-Box",
            RandomForestRegressor(n_estimators=150, max_depth=18, random_state=42, n_jobs=-1),
        ),
        (
            "LGBMRegressor",
            "Black-Box",
            LGBMRegressor(random_state=42, n_jobs=-1, verbose=-1),
        ),
        (
            "XGBRegressor",
            "Black-Box",
            XGBRegressor(random_state=42, n_jobs=-1, tree_method="hist"),
        ),
    ]

    comparison_rows = []
    for name, category, estimator in candidates:
        logger.info(f"Evaluating 5-fold CV for {name}...")
        metrics = evaluate_cv(estimator, X_train, y_train, cv)
        row = {"model": name, "category": category, **metrics}
        comparison_rows.append(row)
        logger.info(
            f"  {name}: CV MAE={metrics['cv_mae_mean']:.4f}, "
            f"CV RMSE={metrics['cv_rmse_mean']:.4f}, CV R2={metrics['cv_r2_mean']:.4f}"
        )

    comparison_df = pd.DataFrame(comparison_rows).sort_values("cv_mae_mean").reset_index(drop=True)
    comparison_path = reports_dir / "baseline_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    logger.info(f"Saved baseline comparison to {comparison_path}")

    logger.info("Starting leak-free Optuna 5-fold CV tuning for LightGBM (25 trials)...")
    lgbm_tuning = tune_lgbm(X_train, y_train, cv, n_trials=25)
    logger.info(
        f"Best LightGBM CV: MAE={lgbm_tuning['cv_metrics']['cv_mae_mean']:.4f}, "
        f"RMSE={lgbm_tuning['cv_metrics']['cv_rmse_mean']:.4f}, "
        f"R2={lgbm_tuning['cv_metrics']['cv_r2_mean']:.4f}"
    )

    logger.info("Starting leak-free Optuna 5-fold CV tuning for XGBoost (25 trials)...")
    xgb_tuning = tune_xgb(X_train, y_train, cv, n_trials=25)
    logger.info(
        f"Best XGBoost CV: MAE={xgb_tuning['cv_metrics']['cv_mae_mean']:.4f}, "
        f"RMSE={xgb_tuning['cv_metrics']['cv_rmse_mean']:.4f}, "
        f"R2={xgb_tuning['cv_metrics']['cv_r2_mean']:.4f}"
    )

    best_model_name = (
        "LightGBM"
        if lgbm_tuning["cv_metrics"]["cv_mae_mean"] <= xgb_tuning["cv_metrics"]["cv_mae_mean"]
        else "XGBoost"
    )
    logger.info(f"Selected best tuned model by 5-fold CV MAE: {best_model_name}")

    tuning_summary = {
        "cv_folds": 5,
        "selected_model": best_model_name,
        "LightGBM": lgbm_tuning,
        "XGBoost": xgb_tuning,
    }
    tuning_path = reports_dir / "tuning_results.json"
    with open(tuning_path, "w", encoding="utf-8") as f:
        json.dump(tuning_summary, f, indent=2)
    logger.info(f"Saved tuning results to {tuning_path}")

    with open(params_path, "r", encoding="utf-8") as f:
        params_cfg = yaml.safe_load(f)

    params_cfg["Train"] = {
        "Selected_Model": best_model_name,
        "LightGBM": lgbm_tuning["best_params"],
        "XGBoost": xgb_tuning["best_params"],
    }
    with open(params_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(params_cfg, f, sort_keys=False)
    logger.info(f"Updated {params_path} with tuned hyperparameters")
