# Swiggy Delivery Time Predictor (Explainable ML & MLOps)

**Live App:** https://dl-project-36412-33943.streamlit.app/

End-to-end machine learning pipeline and interactive Streamlit web application that predicts food delivery time (in minutes) using a tuned **XGBoost** regressor and explains every individual prediction locally using both **TreeSHAP** and **LIME**.

## Project Highlights

- **Dataset:** 45,593 raw Swiggy delivery records (38,064 complete rows after cleaning and dropping missing values: 28,540 training rows and 9,524 held-out test rows).
- **Features:** 18 input features (16 independent features plus 2 calendar/time-derived features: `is_weekend` derived from `order_day_of_week`, and `order_time_of_day` derived from `order_time_hour`).
- **Leak-Free Model Selection:** Preprocessing (`MinMaxScaler`, `OneHotEncoder`, `OrdinalEncoder`) is wrapped inside a `scikit-learn` `Pipeline` during 5-fold cross-validation and Optuna hyperparameter tuning on `X_train` only.
- **Best Model Performance (Held-Out Test Set, n = 9,524):**
  - **Tuned XGBoost:** MAE **3.05 min**, RMSE **3.79 min**, R2 **0.8366**
  - **Decision Tree Baseline (depth=8):** MAE 3.78 min, RMSE 4.77 min, R2 0.7410
  - **Linear Regression Baseline:** MAE 4.78 min, RMSE 5.96 min, R2 0.5948
- **Local Explainability (SHAP & LIME):**
  - Both methods explain the exact same raw model output (minutes) mapped back to the 18 original input features.
  - Saved artifacts (`models/shap_explainer.joblib`, `models/lime_artifacts.joblib`) are loaded at runtime with zero retraining on user requests.
  - Evaluated systematically across 30 randomly sampled held-out test rows plus a 5-seed LIME stability check.

## Repository Structure

```text
Swiggy-Delivery-ML-Model/
├── .streamlit/
│   └── config.toml                     # Minimalist light theme configuration
├── data/
│   ├── raw/                            # Place swiggy.csv here (gitignored)
│   ├── cleaned/                        # Output of data_cleaning.py (gitignored)
│   ├── interim/                        # train.csv and test.csv splits (gitignored)
│   └── processed/                      # Transformed train/test matrices (gitignored)
├── models/
│   ├── preprocessor.joblib             # Fitted ColumnTransformer (train split only)
│   ├── model.joblib                    # Final tuned XGBoost model
│   ├── baseline_linear.joblib          # Interpretable LinearRegression baseline
│   ├── feature_metadata.json           # Schema, categories, ranges, feature mappings
│   ├── shap_explainer.joblib           # Pre-built TreeSHAP explainer
│   └── lime_artifacts.joblib           # Encoded training background for LIME
├── reports/
│   ├── baseline_comparison.csv         # 5-fold CV comparison of 5 candidate models
│   ├── tuning_results.json             # Leak-free Optuna CV search results
│   ├── test_metrics.json               # Held-out test evaluation & trade-off metrics
│   ├── final_model_comparison.csv      # Final summary table
│   ├── explainability_30_samples.csv   # Per-row SHAP/LIME metrics (30 test rows)
│   ├── lime_seed_stability.csv         # 5-seed LIME stability run table
│   └── explainability_summary.json     # Aggregate stats, 3 cases, seed stability
├── src/
│   ├── data/
│   │   ├── data_cleaning.py            # Cleaning & feature engineering (18 features)
│   │   └── data_preparation.py         # 75/25 train-test split
│   ├── features/
│   │   └── data_preprocessing.py       # Fit preprocessor on train, transform splits
│   ├── models/
│   │   ├── model_selection.py          # 5-fold CV baselines + Optuna tuning
│   │   ├── train.py                    # Train final model & write feature metadata
│   │   └── evaluation.py               # Held-out test evaluation
│   ├── inference/
│   │   ├── predictor.py                # Input validation, Haversine distance, prediction
│   │   └── restaurants.py              # Verified coordinates across all 22 cities
│   └── explainability/
│       ├── explainer.py                # TreeSHAP + LIME + agreement + plain-language
│       ├── build_artifacts.py          # Persist SHAP and LIME artifacts to models/
│       └── evaluate_explanations.py    # 30-sample evaluation + 5-seed stability check
├── streamlit_app.py                    # Interactive Streamlit web application
├── params.yaml                         # Split config & tuned hyperparameters
└── requirements.txt                    # Pinned Python dependencies
```

## Model Comparison Summary

| Model | Category | 5-Fold CV MAE (min) | Held-Out Test MAE (min) | Test RMSE (min) | Test R2 |
|---|---|---:|---:|---:|---:|
| LinearRegression | Interpretable Baseline | 4.7379 | 4.7774 | 5.9625 | 0.5948 |
| DecisionTreeRegressor (depth=8) | Interpretable Baseline | 3.7223 | 3.7778 | 4.7671 | 0.7410 |
| RandomForestRegressor | Black-Box (default) | 3.1137 | - | - | - |
| LGBMRegressor | Black-Box (tuned) | 3.0508 | - | - | - |
| **XGBRegressor (Selected)** | **Black-Box (tuned)** | **3.0415** | **3.0505** | **3.7867** | **0.8366** |

Tuned XGBoost reduces test MAE by **1.73 min (36.1%)** compared to Linear Regression and by **0.73 min (19.3%)** compared to the depth-8 Decision Tree.

## Explainability Evaluation Summary (30 Held-Out Test Rows)

| Metric | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|
| LIME Local Weighted Fidelity (R2) | 0.3126 | 0.2955 | 0.1443 | 0.5083 |
| SHAP Abs. Reconstruction Error (min) | 1.09e-05 | 8.98e-06 | 1.84e-07 | 2.78e-05 |
| Top-3 Feature Agreement (shared / 3) | 0.4778 | 0.5000 | 0.0000 | 0.6667 |
| Directional Agreement (28 rows with >= 1 shared) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

- **5-Seed LIME Stability (test index 5327, seeds 11, 22, 33, 44, 55):** Mean pairwise Top-3 overlap is **0.8667** (min **0.6667**). Core numeric/ordinal drivers (`vehicle_condition`, `traffic`) appear in Top-3 in 5/5 runs, whereas rare binary `festival` (2.1% positive rate in training) exhibits higher sampling variance across seeds.

## Quickstart: Run the Web App Locally

The repository includes all pre-trained model and explainer artifacts in `models/`, so you can launch the web app directly without retraining.

**Environment:** Python 3.13

```powershell
# 1. Clone the repository
git clone https://github.com/BaziqDS/Swiggy-Delivery-Time-Predictor.git
cd Swiggy-Delivery-Time-Predictor

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit web app
streamlit run streamlit_app.py
```

## Reproducing the Full Pipeline from Raw Data

1. Download the raw Swiggy delivery dataset (`swiggy.csv`, 45,593 rows, 20 columns) and place it at `data/raw/swiggy.csv`.
2. Run each stage in order:

```powershell
python src/data/data_cleaning.py
python src/data/data_preparation.py
python src/features/data_preprocessing.py
python src/models/model_selection.py
python src/models/train.py
python src/models/evaluation.py
python -m src.explainability.build_artifacts
python -m src.explainability.evaluate_explanations
```

## Deploying on Streamlit Community Cloud

1. Push the repository (including `models/*.joblib`, `models/feature_metadata.json`, `.streamlit/config.toml`, `requirements.txt`, and `streamlit_app.py`) to GitHub.
2. In **Streamlit Community Cloud**, create a new app pointing to:
   - **Repository:** `BaziqDS/Swiggy-Delivery-Time-Predictor`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
   - **Python version (Advanced Settings):** `3.13`
3. Deploy. The app loads the saved artifacts directly from `models/` with no external APIs or retraining required.
