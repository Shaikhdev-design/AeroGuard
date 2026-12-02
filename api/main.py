
from pathlib import Path
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.feature_engineering import (
    engineer_engine_features,
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
)


# ==================================================
# PATHS AND MODEL LOADING
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "aeroguard_best_model.joblib"
FEATURES_PATH = PROJECT_ROOT / "models" / "model_features.json"

DATABASE_PATH = PROJECT_ROOT / "data" / "aeroguard_monitoring.db"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not FEATURES_PATH.exists():
    raise FileNotFoundError(f"Feature list not found: {FEATURES_PATH}")

model = joblib.load(MODEL_PATH)

with open(FEATURES_PATH, "r") as file:
    MODEL_FEATURES = json.load(file)

if len(MODEL_FEATURES) != 172:
    raise ValueError(
        f"Expected 172 features, found {len(MODEL_FEATURES)}"
    )

RAW_SEQUENCE_COLUMNS = (
    ["cycle"] + SETTING_COLUMNS + SENSOR_COLUMNS
)


# ==================================================
# SQLITE DATABASE
# ==================================================

def get_database_connection():
    """Create a new SQLite connection."""

    connection = sqlite3.connect(
        DATABASE_PATH,
        timeout=30,
    )

    connection.row_factory = sqlite3.Row

    return connection


def initialize_database():
    """Create the monitoring table if it does not exist."""

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with get_database_connection() as connection:

        connection.execute("PRAGMA journal_mode=WAL")

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS engine_monitoring (
                engine_id INTEGER PRIMARY KEY,
                readings_json TEXT NOT NULL,
                prediction_history_json TEXT NOT NULL,
                latest_prediction_json TEXT NOT NULL,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        connection.commit()


def get_engine_state(engine_id):
    """Retrieve a monitoring session from SQLite."""

    with get_database_connection() as connection:

        row = connection.execute(
            """
            SELECT
                readings_json,
                prediction_history_json,
                latest_prediction_json
            FROM engine_monitoring
            WHERE engine_id = ?
            """,
            (engine_id,),
        ).fetchone()

    if row is None:
        return None

    return {
        "readings": json.loads(row["readings_json"]),
        "prediction_history": json.loads(
            row["prediction_history_json"]
        ),
        "latest_prediction": json.loads(
            row["latest_prediction_json"]
        ),
    }


def create_engine_state(engine_id, state):
    """Create a new persistent monitoring session."""

    with get_database_connection() as connection:

        connection.execute(
            """
            INSERT INTO engine_monitoring (
                engine_id,
                readings_json,
                prediction_history_json,
                latest_prediction_json
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                engine_id,
                json.dumps(state["readings"], allow_nan=False),
                json.dumps(
                    state["prediction_history"],
                    allow_nan=False,
                ),
                json.dumps(
                    state["latest_prediction"],
                    allow_nan=False,
                ),
            ),
        )

        connection.commit()


def update_engine_state(engine_id, state):
    """Persist an existing monitoring session."""

    with get_database_connection() as connection:

        cursor = connection.execute(
            """
            UPDATE engine_monitoring
            SET
                readings_json = ?,
                prediction_history_json = ?,
                latest_prediction_json = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE engine_id = ?
            """,
            (
                json.dumps(state["readings"], allow_nan=False),
                json.dumps(
                    state["prediction_history"],
                    allow_nan=False,
                ),
                json.dumps(
                    state["latest_prediction"],
                    allow_nan=False,
                ),
                engine_id,
            ),
        )

        connection.commit()

        return cursor.rowcount > 0


def delete_engine_state(engine_id):
    """Delete a monitoring session from SQLite."""

    with get_database_connection() as connection:

        cursor = connection.execute(
            """
            DELETE FROM engine_monitoring
            WHERE engine_id = ?
            """,
            (engine_id,),
        )

        connection.commit()

        return cursor.rowcount > 0


# Initialize the database when the API starts.
initialize_database()


# ==================================================
# FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="AeroGuard API",
    description=(
        "Predictive aircraft engine Remaining Useful Life "
        "estimation and incremental engine monitoring using "
        "NASA C-MAPSS FD001."
    ),
    version="4.0.0",
)


# ==================================================
# REQUEST SCHEMAS
# ==================================================

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, float]


class SequencePredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    engine_id: int = Field(gt=0)

    readings: list[dict[str, float]] = Field(min_length=20)


class NewReadingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reading: dict[str, float]


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def classify_risk(rul: float) -> str:
    """Illustrative project-defined risk categories."""

    if rul <= 20:
        return "Critical"

    if rul <= 50:
        return "Warning"

    return "Healthy"


def validate_readings(readings):
    """Validate raw engine readings and consecutive cycle numbers."""

    if len(readings) < 20:
        raise HTTPException(
            status_code=422,
            detail="At least 20 readings are required.",
        )

    expected_columns = set(RAW_SEQUENCE_COLUMNS)
    validated_readings = []

    for index, reading in enumerate(readings):

        if not isinstance(reading, dict):
            raise HTTPException(
                status_code=422,
                detail=f"Reading {index} must be an object.",
            )

        received_columns = set(reading.keys())

        missing = sorted(expected_columns - received_columns)
        extra = sorted(received_columns - expected_columns)

        if missing or extra:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": f"Invalid reading at index {index}.",
                    "missing_fields": missing,
                    "extra_fields": extra,
                },
            )

        try:
            numeric_reading = {
                column: float(reading[column])
                for column in RAW_SEQUENCE_COLUMNS
            }
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=422,
                detail=f"Reading {index} contains non-numeric values.",
            )

        if not np.isfinite(
            list(numeric_reading.values())
        ).all():
            raise HTTPException(
                status_code=422,
                detail=f"Reading {index} contains NaN or infinity.",
            )

        cycle_value = numeric_reading["cycle"]

        if not cycle_value.is_integer() or cycle_value < 1:
            raise HTTPException(
                status_code=422,
                detail="Cycle values must be positive integers.",
            )

        numeric_reading["cycle"] = int(cycle_value)

        validated_readings.append(numeric_reading)

    cycles = [
        reading["cycle"]
        for reading in validated_readings
    ]

    expected_cycles = list(range(1, len(cycles) + 1))

    if cycles != expected_cycles:
        raise HTTPException(
            status_code=422,
            detail=(
                "Readings must be consecutive, ordered, "
                "and start at cycle 1."
            ),
        )

    return validated_readings


def generate_prediction(feature_data):
    """Generate RUL prediction using the trained model."""

    if not np.isfinite(
        feature_data.to_numpy(dtype=float)
    ).all():
        raise HTTPException(
            status_code=422,
            detail="Feature values must be finite.",
        )

    try:
        raw_prediction = float(
            model.predict(feature_data)[0]
        )
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Model prediction failed: {str(error)}",
        )

    predicted_rul = max(0.0, raw_prediction)

    return {
        "predicted_rul_cycles": round(predicted_rul, 2),
        "risk_category": classify_risk(predicted_rul),
        "model_prediction_raw": round(raw_prediction, 2),
        "unit": "cycles",
    }


def predict_from_sequence(engine_id, readings):
    """Engineer the complete history and predict its latest cycle."""

    raw_data = pd.DataFrame(readings)

    raw_data.insert(
        0,
        "engine_id",
        engine_id,
    )

    try:
        engineered_data = engineer_engine_features(raw_data)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Feature engineering failed: {str(error)}",
        )

    latest_record = engineered_data.iloc[[-1]].copy()

    missing_features = [
        feature
        for feature in MODEL_FEATURES
        if feature not in latest_record.columns
    ]

    if missing_features:
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Generated features do not match the model.",
                "missing_features": missing_features,
            },
        )

    feature_data = latest_record[MODEL_FEATURES].copy()

    feature_data = feature_data.replace(
        [np.inf, -np.inf],
        np.nan,
    ).fillna(0)

    result = generate_prediction(feature_data)

    return {
        "engine_id": engine_id,
        "latest_cycle": int(readings[-1]["cycle"]),
        "history_length": len(readings),
        "feature_count": len(MODEL_FEATURES),
        **result,
    }


# ==================================================
# ROOT ENDPOINT
# ==================================================

@app.get("/")
def home():

    return {
        "message": "AeroGuard API is running",
        "status": "healthy",
        "version": "4.0.0",
        "documentation": "/docs",
    }


# ==================================================
# MODEL INFORMATION
# ==================================================

@app.get("/model-info")
def model_info():

    return {
        "project": "AeroGuard",
        "model_type": type(model).__name__,
        "dataset": "NASA C-MAPSS FD001",
        "prediction_target": "Remaining Useful Life",
        "number_of_features": len(MODEL_FEATURES),
        "evaluation_metrics": {
            "official_test_mae_cycles": 23.33,
            "official_test_rmse_cycles": 28.2312,
            "official_test_r2": 0.5385,
            "official_test_nasa_score": 4651.7572,
        },
        "risk_thresholds": {
            "critical": "RUL <= 20 cycles",
            "warning": "21-50 cycles",
            "healthy": "RUL > 50 cycles",
        },
        "monitoring_storage": "SQLite persistent storage",
        "disclaimer": (
            "Research and educational prototype only. "
            "Not certified for aviation safety or maintenance decisions."
        ),
    }


# ==================================================
# ENGINEERED-FEATURE PREDICTION
# ==================================================

@app.post("/predict")
def predict_rul(request: PredictionRequest):

    input_features = request.features

    expected = set(MODEL_FEATURES)
    received = set(input_features.keys())

    missing = sorted(expected - received)
    extra = sorted(received - expected)

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Feature mismatch.",
                "missing_features": missing,
                "extra_features": extra,
            },
        )

    try:
        feature_data = pd.DataFrame(
            [[input_features[name] for name in MODEL_FEATURES]],
            columns=MODEL_FEATURES,
        )
    except (TypeError, ValueError, KeyError):
        raise HTTPException(
            status_code=422,
            detail="All 172 features must be numeric.",
        )

    return {
        "project": "AeroGuard",
        **generate_prediction(feature_data),
        "disclaimer": (
            "Research and educational prototype only. "
            "Not certified for aviation safety or real-world maintenance decisions."
        ),
    }


# ==================================================
# FULL-SEQUENCE PREDICTION
# ==================================================

@app.post("/predict-sequence")
def predict_sequence(request: SequencePredictionRequest):

    readings = validate_readings(request.readings)

    result = predict_from_sequence(
        request.engine_id,
        readings,
    )

    return {
        "project": "AeroGuard",
        **result,
        "disclaimer": (
            "Research and educational prototype only. "
            "Not certified for aviation safety or maintenance decisions."
        ),
    }


# ==================================================
# START ENGINE MONITORING
# ==================================================

@app.post("/monitor/start")
def start_monitoring(request: SequencePredictionRequest):

    engine_id = request.engine_id

    # Check persistent storage instead of process memory.
    if get_engine_state(engine_id) is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Engine {engine_id} is already being monitored. "
                "Reset it before registering again."
            ),
        )

    readings = validate_readings(request.readings)

    prediction = predict_from_sequence(
        engine_id,
        readings,
    )

    state = {
        "readings": readings,
        "prediction_history": [
            {
                "cycle": prediction["latest_cycle"],
                "predicted_rul_cycles": prediction["predicted_rul_cycles"],
                "risk_category": prediction["risk_category"],
            }
        ],
        "latest_prediction": prediction,
    }

    try:
        create_engine_state(engine_id, state)
    except sqlite3.IntegrityError:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Engine {engine_id} is already being monitored. "
                "Reset it before registering again."
            ),
        )

    return {
        "message": "Engine monitoring started successfully.",
        **prediction,
        "monitoring_status": "active",
    }


# ==================================================
# ADD A NEW SENSOR READING
# ==================================================

@app.post("/monitor/{engine_id}/update")
def update_monitoring(
    engine_id: int,
    request: NewReadingRequest,
):

    state = get_engine_state(engine_id)

    if state is None:
        raise HTTPException(
            status_code=404,
            detail=f"Engine {engine_id} is not registered for monitoring.",
        )

    new_reading = request.reading

    expected_columns = set(RAW_SEQUENCE_COLUMNS)
    received_columns = set(new_reading.keys())

    missing = sorted(expected_columns - received_columns)
    extra = sorted(received_columns - expected_columns)

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Invalid new sensor reading.",
                "missing_fields": missing,
                "extra_fields": extra,
            },
        )

    try:
        new_reading = {
            column: float(new_reading[column])
            for column in RAW_SEQUENCE_COLUMNS
        }
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=422,
            detail="All sensor readings must be numeric.",
        )

    if not np.isfinite(
        list(new_reading.values())
    ).all():
        raise HTTPException(
            status_code=422,
            detail="Sensor values must be finite.",
        )

    new_cycle = new_reading["cycle"]

    if not new_cycle.is_integer() or new_cycle < 1:
        raise HTTPException(
            status_code=422,
            detail="Cycle must be a positive integer.",
        )

    new_reading["cycle"] = int(new_cycle)

    expected_cycle = state["readings"][-1]["cycle"] + 1

    if new_reading["cycle"] != expected_cycle:
        raise HTTPException(
            status_code=422,
            detail=f"Expected cycle {expected_cycle}.",
        )

    # Work on a separate state copy. The database is only
    # updated after feature engineering and prediction succeed.
    updated_state = {
        "readings": list(state["readings"]),
        "prediction_history": list(state["prediction_history"]),
        "latest_prediction": state["latest_prediction"],
    }

    updated_state["readings"].append(new_reading)

    prediction = predict_from_sequence(
        engine_id,
        updated_state["readings"],
    )

    updated_state["latest_prediction"] = prediction

    updated_state["prediction_history"].append(
        {
            "cycle": prediction["latest_cycle"],
            "predicted_rul_cycles": prediction["predicted_rul_cycles"],
            "risk_category": prediction["risk_category"],
        }
    )

    if not update_engine_state(engine_id, updated_state):
        raise HTTPException(
            status_code=404,
            detail=f"Engine {engine_id} monitoring session no longer exists.",
        )

    return {
        "message": "Engine prediction updated successfully.",
        **prediction,
        "monitoring_status": "active",
    }


# ==================================================
# GET CURRENT ENGINE MONITORING STATUS
# ==================================================

@app.get("/monitor/{engine_id}")
def get_monitoring_status(engine_id: int):

    state = get_engine_state(engine_id)

    if state is None:
        raise HTTPException(
            status_code=404,
            detail=f"Engine {engine_id} is not registered.",
        )

    return {
        "engine_id": engine_id,
        "monitoring_status": "active",
        "total_readings": len(state["readings"]),
        "latest_prediction": state["latest_prediction"],
        "prediction_history": state["prediction_history"],
    }


# ==================================================
# RESET ENGINE MONITORING
# ==================================================

@app.delete("/monitor/{engine_id}/reset")
def reset_monitoring(engine_id: int):

    deleted = delete_engine_state(engine_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail=f"Engine {engine_id} is not registered.",
        )

    return {
        "message": f"Monitoring reset for engine {engine_id}.",
        "monitoring_status": "inactive",
    }
