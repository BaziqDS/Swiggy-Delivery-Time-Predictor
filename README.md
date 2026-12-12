# Swiggy Delivery Time Prediction Model

A **machine learning** project to predict delivery times for Swiggy App orders using various regression models and data preprocessing techniques.

## Features

- **Data Pipeline**: Automated data cleaning, preprocessing, and feature engineering
- **Model Training**: Multiple regression models including Random Forest, LightGBM, and stacking ensembles
- **Model Evaluation**: Comprehensive evaluation metrics and comparison
- **Web Application**: Streamlit-based frontend for model predictions
- **CI/CD Pipeline**: Automated testing and deployment using GitHub Actions
- **Data Version Control**: DVC for tracking data and model versions

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd SwiggyModel
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

3. Set up DVC:
   ```bash
   dvc pull
   ```

## Usage

### Data Processing
Run the data pipeline to clean and preprocess the data:
```bash
python src/data/data_cleaning.py
python src/features/data_preprocessing.py
```

### Model Training
Train the models using the prepared data:
```bash
python src/models/train.py
```

### Model Evaluation
Evaluate model performance:
```bash
python src/models/evaluation.py
```

### Web Application
Run the Streamlit app for predictions:
```bash
streamlit run app.py
```

Or the frontend:
```bash
python frontend.py
```

### Jupyter Notebooks
Explore the analysis in the `notebooks/` directory:
- `EDA.ipynb`: Exploratory data analysis
- `Data_cleaning.ipynb`: Data cleaning process
- `Model_Selection.ipynb`: Model comparison and selection
- `Final_Estimator.ipynb`: Final model training and evaluation

## Project Structure

```
├── data/                    # Data files
│   ├── raw/                 # Raw data (swiggy.csv)
│   ├── interim/             # Intermediate processed data
│   ├── processed/           # Final processed data
│   └── cleaned/             # Cleaned datasets
├── docs/                    # Documentation
├── models/                  # Trained models
├── notebooks/               # Jupyter notebooks for analysis
├── reports/figures/         # Generated plots and figures
├── scripts/                 # Utility scripts
├── src/                     # Source code
│   ├── data/                # Data processing scripts
│   ├── features/            # Feature engineering
│   ├── models/              # Model training and evaluation
│   └── visualization/       # Visualization scripts
├── tests/                   # Unit tests
├── app.py                   # Main Streamlit application
├── frontend.py              # Additional frontend interface
├── dvc.yaml                 # DVC pipeline configuration
├── requirements.txt         # Python dependencies
└── README.md               
```

## Requirements

- Python 3.8+
- DVC
- Git
- See `requirements.txt` for detailed dependencies

## CI/CD

The project uses GitHub Actions for continuous integration. Workflows are defined in `.github/workflows/ci-cd.yaml`.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes and add tests
4. Submit a pull request

<small>Project based on the [cookiecutter data science project template](https://drivendata.github.io/cookiecutter-data-science/).</small>
