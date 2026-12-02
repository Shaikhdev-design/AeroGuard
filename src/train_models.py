
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

MODELS.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

TARGET = "rul"
GROUP = "engine_id"
RANDOM_STATE = 42

PSEUDO_CUTOFFS_PER_ENGINE = 5
MAX_SIMULATED_RUL = 145


def nasa_score(y_true, y_pred):
    """NASA asymmetric scoring function."""
    difference = np.asarray(y_pred) - np.asarray(y_true)

    penalties = np.where(
        difference < 0,
        np.expm1(-difference / 13.0),
        np.expm1(difference / 10.0)
    )

    return float(np.sum(penalties))


def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    score = nasa_score(y_true, y_pred)

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "NASA_score": score,
        "NASA_score_per_prediction": float(score / len(y_true))
    }


def create_models():
    return {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }


def create_pseudo_test_set(validation_df, feature_matrix):
    """
    Simulate engines observed before failure.

    For each held-out engine, select five earlier cycles
    with known positive RUL. Only those observations are
    used for pseudo-test evaluation.
    """
    rng = np.random.default_rng(RANDOM_STATE)

    selected_indices = []
    selected_rul = []
    selected_engine_ids = []
    selected_cycles = []

    for engine_id, engine_data in validation_df.groupby(GROUP):
        max_available_rul = int(engine_data[TARGET].max())

        upper_rul = min(
            MAX_SIMULATED_RUL,
            max_available_rul
        )

        if upper_rul < 1:
            continue

        number_of_cutoffs = min(
            PSEUDO_CUTOFFS_PER_ENGINE,
            upper_rul
        )

        sampled_ruls = rng.choice(
            np.arange(1, upper_rul + 1),
            size=number_of_cutoffs,
            replace=False
        )

        for rul_value in sampled_ruls:
            matching_rows = engine_data[
                engine_data[TARGET] == rul_value
            ]

            if matching_rows.empty:
                continue

            row_index = matching_rows.index[0]

            selected_indices.append(row_index)
            selected_rul.append(float(rul_value))
            selected_engine_ids.append(engine_id)
            selected_cycles.append(
                int(validation_df.loc[row_index, "cycle"])
            )

    if not selected_indices:
        raise ValueError("No pseudo-test observations could be created.")

    pseudo_X = feature_matrix.loc[selected_indices]

    pseudo_y = np.asarray(selected_rul, dtype=float)

    metadata = pd.DataFrame({
        "engine_id": selected_engine_ids,
        "cycle": selected_cycles,
        "actual_rul": selected_rul
    })

    return pseudo_X, pseudo_y, metadata


def main():
    print("\n" + "=" * 65)
    print("AEROGUARD - CENSORED ENGINE MODEL EVALUATION")
    print("NASA C-MAPSS FD001")
    print("=" * 65)

    # 1. Load data
    train_path = PROCESSED / "train_fd001_features.csv"
    test_path = PROCESSED / "test_fd001_final_features.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError("Required feature datasets are missing.")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    required = {TARGET, GROUP, "cycle"}

    if not required.issubset(train_df.columns):
        raise ValueError(f"Training data must contain {required}")

    if not required.issubset(test_df.columns):
        raise ValueError(f"Test data must contain {required}")

    print(f"\nTraining rows: {len(train_df):,}")
    print(f"Training engines: {train_df[GROUP].nunique()}")
    print(f"Official test engines: {test_df[GROUP].nunique()}")

    # 2. Select model features
    excluded = {
        GROUP,
        TARGET,
        "rul_capped_125",
        "engine_final_cycle",
        "Unnamed: 0"
    }

    feature_columns = [
        col for col in train_df.columns
        if col not in excluded
        and pd.api.types.is_numeric_dtype(train_df[col])
    ]

    missing = [
        col for col in feature_columns
        if col not in test_df.columns
    ]

    if missing:
        raise ValueError(f"Missing test features: {missing}")

    X = (
        train_df[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    y = train_df[TARGET].astype(float)
    groups = train_df[GROUP]

    X_test = (
        test_df[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    y_test = test_df[TARGET].astype(float)

    print(f"Model features: {len(feature_columns)}")

    # 3. Engine-wise split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_idx, val_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    val_df = train_df.iloc[val_idx].copy()

    train_engines = set(groups.iloc[train_idx].unique())
    val_engines = set(groups.iloc[val_idx].unique())

    if train_engines.intersection(val_engines):
        raise AssertionError("Engine leakage detected.")

    print("\nENGINE-WISE SPLIT")
    print(f"Training engines: {len(train_engines)}")
    print(f"Validation engines: {len(val_engines)}")
    print("Engine overlap: 0")

    # 4. Build simulated censored validation observations
    print("\nCREATING SIMULATED CENSORED ENGINE OBSERVATIONS")

    X_val, y_val, validation_metadata = create_pseudo_test_set(
        val_df,
        X
    )

    if (y_val <= 0).any():
        raise AssertionError("Pseudo-test contains zero or negative RUL.")

    print(f"Validation engines: {validation_metadata[GROUP].nunique()}")
    print(f"Pseudo-test observations: {len(X_val)}")
    print(f"Cutoffs per engine: up to {PSEUDO_CUTOFFS_PER_ENGINE}")
    print(f"Minimum simulated RUL: {y_val.min():.0f}")
    print(f"Maximum simulated RUL: {y_val.max():.0f}")

    # 5. Train and compare models
    print("\nTRAINING AND COMPARING MODELS")

    results = {}
    models = create_models()
    validation_predictions = {}

    for name, model in models.items():
        print("\n" + "-" * 60)
        print(f"Training {name}")
        print("-" * 60)

        model.fit(X_train, y_train)

        predictions = np.maximum(
            model.predict(X_val),
            0
        )

        metrics = calculate_metrics(y_val, predictions)

        results[name] = metrics
        validation_predictions[name] = predictions

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    # 6. Select by simulated censored validation NASA score
    best_name = min(
        results,
        key=lambda name: results[name]["NASA_score"]
    )

    print("\n" + "=" * 65)
    print("MODEL SELECTION")
    print("=" * 65)
    print(f"Selected model: {best_name}")
    print("Selection criterion: Lowest pseudo-test NASA score")

    # Retrain selected model using all complete training engines.
    final_model = create_models()[best_name]
    final_model.fit(X, y)

    model_path = MODELS / "aeroguard_best_model.joblib"
    joblib.dump(final_model, model_path)

    with open(MODELS / "model_features.json", "w") as file:
        json.dump(feature_columns, file, indent=4)

    # 7. Official NASA test evaluation
    print("\n" + "=" * 65)
    print("OFFICIAL NASA FD001 TEST EVALUATION")
    print("=" * 65)

    test_predictions = np.maximum(
        final_model.predict(X_test),
        0
    )

    official_metrics = calculate_metrics(
        y_test,
        test_predictions
    )

    print(f"Test engines: {len(y_test)}")

    for metric, value in official_metrics.items():
        print(f"{metric}: {value:.4f}")

    # Save official predictions.
    official_output = pd.DataFrame({
        "engine_id": test_df[GROUP].values,
        "actual_rul": y_test.values,
        "predicted_rul": test_predictions,
        "prediction_error": test_predictions - y_test.values
    })

    official_output.to_csv(
        REPORTS / "official_test_predictions.csv",
        index=False
    )

    # Save pseudo-test validation predictions.
    validation_output = validation_metadata.copy()

    validation_output["predicted_rul"] = (
        validation_predictions[best_name]
    )

    validation_output["prediction_error"] = (
        validation_output["predicted_rul"]
        - validation_output["actual_rul"]
    )

    validation_output.to_csv(
        REPORTS / "validation_pseudo_test_predictions.csv",
        index=False
    )

    # Save predictions from all models for comparison.
    comparison_output = validation_metadata.copy()

    for name, predictions in validation_predictions.items():
        comparison_output[
            name.lower().replace(" ", "_") + "_prediction"
        ] = predictions

    comparison_output.to_csv(
        REPORTS / "all_model_validation_predictions.csv",
        index=False
    )

    # Save evaluation report.
    report = {
        "project": "AeroGuard",
        "dataset": "NASA C-MAPSS FD001",
        "feature_count": len(feature_columns),
        "validation_method": "Engine-wise split with simulated censoring",
        "training_engines": len(train_engines),
        "validation_engines": len(val_engines),
        "pseudo_test_observations": len(X_val),
        "pseudo_cutoffs_per_engine": PSEUDO_CUTOFFS_PER_ENGINE,
        "engine_overlap": 0,
        "validation_results": results,
        "selected_model": best_name,
        "selection_metric": "Pseudo-test NASA score",
        "official_test_results": official_metrics
    }

    with open(REPORTS / "model_evaluation.json", "w") as file:
        json.dump(report, file, indent=4)

    print("\nSAVED FILES")
    print("Model:", model_path)
    print("Evaluation:", REPORTS / "model_evaluation.json")
    print("Official predictions:", REPORTS / "official_test_predictions.csv")
    print(
        "Validation predictions:",
        REPORTS / "validation_pseudo_test_predictions.csv"
    )

    print("\nMODEL EVALUATION STATUS: PASS")


if __name__ == "__main__":
    main()
