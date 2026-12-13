# Swiggy Delivery Time Predictor

Live app: https://dl-project-36412-33943.streamlit.app/

This project predicts food delivery times in minutes from Swiggy order records across 22 Indian cities and explains each individual prediction locally with TreeSHAP and LIME.

## Overview

- Dataset: 45,593 raw orders cleaned down to 38,064 complete rows (28,540 training, 9,524 held-out test) with 18 input features (16 independent plus 2 time-derived).
- Model: Tuned XGBoost selected via 5-fold cross-validation and Optuna hyperparameter search inside a scikit-learn preprocessing pipeline.
- Explainability: Both TreeSHAP and tabular LIME explain the same model prediction in minutes mapped back to the 18 original features. Pre-built artifacts in `models/` load at startup so the app never retrains on user requests.

## Model Results

| Model | Type | 5-Fold CV MAE (min) | Test MAE (min) | Test RMSE (min) | Test R2 |
|---|---|---:|---:|---:|---:|
| Linear Regression | Interpretable | 4.74 | 4.78 | 5.96 | 0.59 |
| Decision Tree (depth 8) | Interpretable | 3.72 | 3.78 | 4.77 | 0.74 |
| Random Forest (default) | Black-box | 3.11 | N/A | N/A | N/A |
| LightGBM (tuned) | Black-box | 3.05 | N/A | N/A | N/A |
| XGBoost (tuned) | Selected | 3.04 | 3.05 | 3.79 | 0.84 |

Tuned XGBoost cuts test MAE by 1.73 minutes (36%) compared to Linear Regression and by 0.73 minutes (19%) compared to the depth-8 Decision Tree.

## Explainability Evaluation

Evaluated across 30 random held-out test orders (full records in `reports/`):

| Metric | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|
| LIME local fidelity (R2) | 0.31 | 0.30 | 0.14 | 0.51 |
| SHAP reconstruction error (min) | 0.00001 | 0.00001 | 0.00000 | 0.00003 |
| Top-3 feature agreement | 0.48 | 0.50 | 0.00 | 0.67 |
| Directional agreement (n=28 with overlap) | 100% | 100% | 100% | 100% |

On a 5-seed LIME stability check (test index 5327, seeds 11, 22, 33, 44, 55), mean pairwise Top-3 overlap was 0.87 (min 0.67). Core drivers (`vehicle_condition` and `traffic`) stayed in the Top 3 on every run, while the rare `festival` feature (~2% of training orders) moved around across seeds.

## Project Layout

- `src/data/` and `src/features/`: cleaning, 75/25 split, and training-only preprocessing
- `src/models/`: 5-fold CV baselines, Optuna tuning, final training, and test evaluation
- `src/inference/`: input validation, Haversine distance, restaurant coordinates, and prediction
- `src/explainability/`: TreeSHAP, LIME, saved artifact builder, and 30-sample / 5-seed evaluation scripts
- `models/`: saved preprocessor, tuned XGBoost model, linear baseline, feature metadata, and explainer artifacts
- `reports/`: model comparison, tuning logs, test metrics, and explainability evaluation outputs
- `streamlit_app.py`: interactive Streamlit web app

## Run Locally

Pre-trained model and explainer files are already saved in `models/`, so the app runs out of the box on Python 3.13:

```powershell
git clone https://github.com/BaziqDS/Swiggy-Delivery-Time-Predictor.git
cd Swiggy-Delivery-Time-Predictor
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Reproducing From Raw Data

Place the raw Swiggy dataset at `data/raw/swiggy.csv`, then run the pipeline in order:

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
