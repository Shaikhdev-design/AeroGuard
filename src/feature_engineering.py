
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

TRAIN_FILE = PROCESSED / "train_fd001_labeled.csv"
TEST_FILE = PROCESSED / "test_fd001_labeled.csv"
FINAL_FILE = PROCESSED / "test_fd001_final_cycles.csv"

SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
SETTING_COLUMNS = ["setting_1", "setting_2", "setting_3"]

ROLLING_WINDOWS = [5, 10, 20]

IDENTIFIER_COLUMNS = ["engine_id", "cycle"]
BASE_FEATURE_COLUMNS = (
    ["cycle"] + SETTING_COLUMNS + SENSOR_COLUMNS
)


def engineer_engine_features(engine_df):
    """Create historical features for one engine without using future data."""

    engine_df = engine_df.sort_values("cycle").copy()

    # Build all new columns in a dictionary, then concatenate once.
    # This avoids repeated DataFrame insertion and fragmentation warnings.
    engineered = {}

    for sensor in SENSOR_COLUMNS:
        values = engine_df[sensor]

        for window in ROLLING_WINDOWS:
            engineered[f"{sensor}_rolling_mean_{window}"] = (
                values.rolling(
                    window=window,
                    min_periods=1
                ).mean()
            )

            engineered[f"{sensor}_rolling_std_{window}"] = (
                values.rolling(
                    window=window,
                    min_periods=2
                ).std().fillna(0)
            )

        engineered[f"{sensor}_diff"] = values.diff().fillna(0)

    engineered_df = pd.DataFrame(
        engineered,
        index=engine_df.index
    )

    # Keep only common raw columns and generated features.
    base_df = engine_df[
        IDENTIFIER_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS
    ].copy()

    result = pd.concat(
        [base_df, engineered_df],
        axis=1
    )

    # Preserve target labels separately when they exist.
    for target in ["rul", "rul_capped_125"]:
        if target in engine_df.columns:
            result[target] = engine_df[target]

    return result


def build_features(df, dataset_name):
    print(f"\nEngineering features for {dataset_name}...")

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    engine_groups = []

    for _, engine_df in df.groupby("engine_id", sort=False):
        featured = engineer_engine_features(engine_df)
        engine_groups.append(featured)

    result = pd.concat(
        engine_groups,
        ignore_index=True
    )

    print(f"  Records: {len(result):,}")
    print(f"  Total columns: {len(result.columns):,}")

    return result


def main():
    print("=" * 65)
    print("AEROGUARD - ENGINE DEGRADATION FEATURE ENGINEERING")
    print("=" * 65)

    print("\n[1/6] Loading prepared datasets...")

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    test_final = pd.read_csv(FINAL_FILE)

    print(f"Training records: {len(train):,}")
    print(f"Testing records: {len(test):,}")
    print(f"Official final-cycle records: {len(test_final):,}")

    print("\n[2/6] Creating training features...")
    train_features = build_features(train, "TRAINING DATA")

    print("\n[3/6] Creating test features...")
    test_features = build_features(test, "TEST DATA")

    print("\n[4/6] Creating final-cycle benchmark...")

    final_features = (
        test_features
        .sort_values(["engine_id", "cycle"])
        .groupby("engine_id", sort=False)
        .tail(1)
        .sort_values("engine_id")
        .reset_index(drop=True)
    )

    # Official RUL labels are retained from the prepared benchmark.
    label_columns = ["engine_id", "rul"]

    if "rul_capped_125" in test_final.columns:
        label_columns.append("rul_capped_125")

    official_labels = test_final[label_columns].copy()

    # Remove any existing labels before merging the official labels.
    final_features = final_features.drop(
        columns=["rul", "rul_capped_125"],
        errors="ignore"
    )

    final_features = final_features.merge(
        official_labels,
        on="engine_id",
        how="inner",
        validate="one_to_one"
    )

    # These are the only features supplied to the ML models.
    # engine_id is an identifier, not a predictive feature.
    feature_columns = (
        BASE_FEATURE_COLUMNS
        + [
            f"{sensor}_rolling_mean_{window}"
            for sensor in SENSOR_COLUMNS
            for window in ROLLING_WINDOWS
        ]
        + [
            f"{sensor}_rolling_std_{window}"
            for sensor in SENSOR_COLUMNS
            for window in ROLLING_WINDOWS
        ]
        + [
            f"{sensor}_diff"
            for sensor in SENSOR_COLUMNS
        ]
    )

    print("\n[5/6] Validating features and benchmark...")

    # Ensure all three datasets have exactly the same model features.
    for name, dataset in [
        ("Training", train_features),
        ("Test", test_features),
        ("Final benchmark", final_features)
    ]:
        missing = set(feature_columns) - set(dataset.columns)

        if missing:
            raise ValueError(
                f"{name} dataset is missing features: {sorted(missing)}"
            )

        dataset.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True
        )

        dataset[feature_columns] = (
            dataset[feature_columns].fillna(0)
        )

        if dataset[feature_columns].isna().any().any():
            raise ValueError(f"Missing feature values in {name} data.")

    # Split by engine ID, not by individual rows.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, validation_indices = next(
        splitter.split(
            train_features[feature_columns],
            train_features["rul"],
            groups=train_features["engine_id"]
        )
    )

    training_engines = sorted(
        train_features.iloc[train_indices]["engine_id"]
        .unique()
        .tolist()
    )

    validation_engines = sorted(
        train_features.iloc[validation_indices]["engine_id"]
        .unique()
        .tolist()
    )

    if not set(training_engines).isdisjoint(validation_engines):
        raise ValueError("Engine leakage detected!")

    # Save split information for reproducible model training.
    split_info = {
        "random_state": 42,
        "validation_fraction": 0.20,
        "training_engine_count": len(training_engines),
        "validation_engine_count": len(validation_engines),
        "training_engine_ids": training_engines,
        "validation_engine_ids": validation_engines
    }

    with open(
        PROCESSED / "engine_validation_split.json",
        "w"
    ) as file:
        json.dump(split_info, file, indent=4)

    # Benchmark must contain exactly one final observation per test engine.
    if len(final_features) != 100:
        raise ValueError(
            f"Expected 100 benchmark rows, got {len(final_features)}"
        )

    if final_features["engine_id"].nunique() != 100:
        raise ValueError("Duplicate or missing test engine IDs.")

    # Save feature column definitions for consistent future inference.
    with open(
        PROCESSED / "feature_columns.json",
        "w"
    ) as file:
        json.dump(feature_columns, file, indent=4)

    print("\n[6/6] Saving engineered datasets...")

    outputs = {
        "train_fd001_features.csv": train_features,
        "test_fd001_features.csv": test_features,
        "test_fd001_final_features.csv": final_features
    }

    for filename, dataset in outputs.items():
        dataset.to_csv(
            PROCESSED / filename,
            index=False
        )

    print("\n" + "=" * 65)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 65)

    print(f"\nModel feature count: {len(feature_columns)}")
    print(f"Training shape: {train_features.shape}")
    print(f"Test shape: {test_features.shape}")
    print(f"Final benchmark shape: {final_features.shape}")

    print("\nEngine-wise validation split:")
    print(f"Training engines: {len(training_engines)}")
    print(f"Validation engines: {len(validation_engines)}")

    print("\nGenerated files:")
    for filename in outputs:
        print(f"  data/processed/{filename}")

    print("  data/processed/engine_validation_split.json")
    print("  data/processed/feature_columns.json")

    print("\nVALIDATION STATUS: PASS")


if __name__ == "__main__":
    main()
