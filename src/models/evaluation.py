import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor

TARGET = "time_taken"

logger = logging.getLogger("model_evaluation")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
logger.addHandler(handler)


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


if __name__ == "__main__":
    root_path = Path(__file__).parent.parent.parent
    train_trans_path = root_path / "data" / "processed" / "train_trans.csv"
    test_trans_path = root_path / "data" / "processed" / "test_trans.csv"
    models_dir = root_path / "models"
    reports_dir = root_path / "reports"
    reports_dir.mkdir(exist_ok=True, parents=True)

    train_df = pd.read_csv(train_trans_path)
    test_df = pd.read_csv(test_trans_path)

    X_train, y_train = train_df.drop(columns=[TARGET]), train_df[TARGET]
    X_test, y_test = test_df.drop(columns=[TARGET]), test_df[TARGET]

    with open(models_dir / "feature_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    selected_model_name = metadata["selected_model"]

    # Load saved final black-box model and linear baseline
    final_model = joblib.load(models_dir / "model.joblib")
    baseline_lr = joblib.load(models_dir / "baseline_linear.joblib")

    # Fit interpretable DecisionTreeRegressor baseline on the same training split for test comparison
    baseline_dt = DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=42)
    baseline_dt.fit(X_train, y_train)

    evaluated_models = [
        ("LinearRegression", "Interpretable Baseline", baseline_lr),
        ("DecisionTreeRegressor (depth=8)", "Interpretable Baseline", baseline_dt),
        (f"Tuned {selected_model_name}", "Selected Black-Box", final_model),
    ]

    rows = []
    results_dict = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "num_raw_features": int(metadata["num_raw_features"]),
        "num_transformed_features": int(metadata["num_transformed_features"]),
        "selected_model": f"Tuned {selected_model_name}",
        "models": {},
    }

    for name, category, mdl in evaluated_models:
        train_m = compute_metrics(y_train, mdl.predict(X_train))
        test_m = compute_metrics(y_test, mdl.predict(X_test))
        results_dict["models"][name] = {
            "category": category,
            "train": train_m,
            "test": test_m,
        }
        rows.append(
            {
                "model": name,
                "category": category,
                "train_mae": round(train_m["mae"], 4),
                "test_mae": round(test_m["mae"], 4),
                "train_rmse": round(train_m["rmse"], 4),
                "test_rmse": round(test_m["rmse"], 4),
                "train_r2": round(train_m["r2"], 4),
                "test_r2": round(test_m["r2"], 4),
            }
        )
        logger.info(
            f"{name} | Train MAE={train_m['mae']:.4f}, R2={train_m['r2']:.4f} | "
            f"Test MAE={test_m['mae']:.4f}, RMSE={test_m['rmse']:.4f}, R2={test_m['r2']:.4f}"
        )

    # Quantify accuracy vs interpretability gain
    lr_test = results_dict["models"]["LinearRegression"]["test"]
    dt_test = results_dict["models"]["DecisionTreeRegressor (depth=8)"]["test"]
    bb_test = results_dict["models"][f"Tuned {selected_model_name}"]["test"]

    results_dict["accuracy_vs_interpretability_gain"] = {
        "mae_reduction_vs_linear_min": round(lr_test["mae"] - bb_test["mae"], 4),
        "mae_reduction_vs_linear_pct": round((lr_test["mae"] - bb_test["mae"]) / lr_test["mae"] * 100, 2),
        "r2_gain_vs_linear": round(bb_test["r2"] - lr_test["r2"], 4),
        "mae_reduction_vs_tree_min": round(dt_test["mae"] - bb_test["mae"], 4),
        "mae_reduction_vs_tree_pct": round((dt_test["mae"] - bb_test["mae"]) / dt_test["mae"] * 100, 2),
        "r2_gain_vs_tree": round(bb_test["r2"] - dt_test["r2"], 4),
    }

    metrics_path = reports_dir / "test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2)
    logger.info(f"Saved held-out test metrics to {metrics_path}")

    comp_df = pd.DataFrame(rows)
    comp_path = reports_dir / "final_model_comparison.csv"
    comp_df.to_csv(comp_path, index=False)
    logger.info(f"Saved final model comparison table to {comp_path}")
