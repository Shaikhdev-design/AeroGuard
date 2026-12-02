
# AeroGuard
### Predictive Aircraft Engine Health Monitoring & Remaining Useful Life Estimation

AeroGuard is a machine learning research prototype that estimates the Remaining Useful Life (RUL) of turbofan engines using historical multivariate sensor data.

The project uses NASA's C-MAPSS FD001 dataset to explore predictive maintenance through time-series feature engineering, regression models, model explainability, and sequential engine monitoring.

## Key Features

- **Remaining Useful Life Prediction:** Estimates the number of operational cycles remaining before engine failure.
- **Time-Series Feature Engineering:** Generates rolling statistical features and sensor trends using historical observations.
- **Model Comparison:** Evaluates Linear Regression, Random Forest, and XGBoost.
- **Model Explainability:** Uses SHAP to identify influential sensor and operating-cycle features.
- **Interactive Dashboard:** Streamlit interface for fleet overview, engine monitoring, sensor analytics, and explainability.
- **REST API:** FastAPI endpoints for individual predictions, sequence predictions, and incremental monitoring.
- **Persistent Monitoring:** SQLite stores engine readings and prediction history across API process restarts.

## Dataset

**NASA C-MAPSS — FD001**

The dataset contains simulated turbofan engine degradation trajectories with multiple operational settings and sensor measurements.

- Training trajectories: 100 engines
- Training observations: 20,631
- Test trajectories: 100 engines
- Test observations: 13,096
- Sensor measurements: 21
- Operational settings: 3

The training RUL target is calculated from each engine's final training cycle. Official test RUL labels are used to reconstruct the remaining useful life at each test observation.

Dataset source: [NASA Prognostics Center of Excellence](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

## Machine Learning Methodology

### 1. Data Preparation
- Parsed NASA C-MAPSS FD001 files.
- Constructed engine-wise time-series observations.
- Generated RUL targets.
- Validated data integrity and official test labels.

### 2. Feature Engineering
Created 172 model features, including:
- Operational settings.
- Sensor measurements.
- Rolling means over 5, 10, and 20 cycles.
- Rolling standard deviations over 5, 10, and 20 cycles.
- One-cycle sensor differences.
- Engine operating cycle.

Rolling features use only current and historical observations to avoid future-data leakage.

### 3. Model Selection
Compared three regression algorithms:
- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

Model selection used engine-wise validation with simulated censored observations rather than randomly splitting individual time-series rows.

### 4. Evaluation

The selected model was retrained on all 100 training engines and evaluated on the official NASA test benchmark, using the final observed cycle of each of the 100 test engines.

| Metric | Official Test Result |
|---|---:|
| MAE | 23.33 cycles |
| RMSE | 28.23 cycles |
| R² | 0.5385 |
| NASA asymmetric score | 4,651.76 |

The MAE indicates an average absolute prediction error of approximately 23.33 remaining cycles on the official test benchmark.

### 5. Explainability
SHAP LinearExplainer was used to examine feature contributions across a sample of 500 observations, with a background sample of 100 observations.

The analysis highlights influential sensor rolling statistics and operating-cycle features.

## System Architecture

```text
          NASA C-MAPSS FD001
                   |
                   v
            Data Preparation
                   |
                   v
          Time-Series Features
             (172 features)
                   |
                   v
           Model Training
     Linear Regression / RF / XGBoost
                   |
                   v
          Model Evaluation
                   |
                   v
          Selected ML Model
                   |
          +--------+---------+
          |                  |
          v                  v
     FastAPI Backend    SHAP Explainability
          |
          v
    Prediction Engine
          |
          v
    SQLite Monitoring
          |
          v
    Streamlit Dashboard
```

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Visualization | Plotly, Matplotlib |
| Dashboard | Streamlit |
| Backend | FastAPI |
| API Validation | Pydantic |
| Database | SQLite |
| Model Persistence | Joblib |
| Testing | Pytest, HTTPX |

## Project Structure

```text
AeroGuard/
├── api/
│   ├── main.py
│   ├── __init__.py
│   ├── test_api.py
│   ├── test_sequence_api.py
│   └── test_monitoring.py
├── dashboard/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   ├── aeroguard_best_model.joblib
│   └── model_features.json
├── reports/
│   ├── figures/
│   ├── model_evaluation.json
│   ├── official_test_predictions.csv
│   └── shap_feature_importance.csv
├── src/
│   ├── prepare_data.py
│   ├── feature_engineering.py
│   ├── train_models.py
│   └── explain_model.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AeroGuard
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the NASA FD001 dataset files in `data/raw/`:

```text
train_FD001.txt
test_FD001.txt
RUL_FD001.txt
```

## Running the Project

Run data preparation:

```bash
python src/prepare_data.py
```

Run feature engineering:

```bash
python src/feature_engineering.py
```

Train and evaluate models:

```bash
python src/train_models.py
```

Generate explainability reports:

```bash
python src/explain_model.py
```

Start the FastAPI server:

```bash
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Start the Streamlit dashboard in another terminal:

```bash
streamlit run dashboard/app.py
```

## Monitoring API

The API supports:
- `POST /predict` — prediction from engineered features.
- `POST /predict-sequence` — prediction from a sensor sequence.
- `POST /monitor/start` — initialize engine monitoring.
- `POST /monitor/{engine_id}/update` — append a new reading and update predictions.
- `GET /monitor/{engine_id}` — retrieve monitoring state.
- `DELETE /monitor/{engine_id}/reset` — reset an engine monitoring session.

Monitoring readings and prediction history are stored in SQLite.

## Important Limitations

AeroGuard is an educational and research prototype, not a certified aviation safety, fault-diagnosis, or maintenance decision system.

- NASA C-MAPSS data is simulated and does not represent actual operational aircraft telemetry.
- Incremental monitoring replays historical dataset observations to simulate sequential sensor updates.
- Risk categories use illustrative, project-defined RUL thresholds: Critical (20 cycles or fewer), Warning (21–50 cycles), and Healthy (above 50 cycles).
- Predictions should not be used to make real aircraft maintenance or flight-safety decisions.

## Future Improvements

- Evaluate on additional NASA C-MAPSS subsets.
- Explore sequence-based deep learning models.
- Add model drift and prediction uncertainty monitoring.
- Improve automated testing and deployment.
- Extend monitoring analytics and historical comparisons.

## Author

Developed as an independent machine learning and predictive maintenance portfolio project.
